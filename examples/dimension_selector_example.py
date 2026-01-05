#!/usr/bin/env python

"""
示例：如何在 PI0/PI05 训练中使用维度筛选处理器

这个示例展示如何修改 processor_pi0.py 或 processor_pi05.py 来只使用前7维的action和observation。
"""

from typing import Any

import torch

from lerobot.configs.types import PipelineFeatureType, PolicyFeature
from lerobot.policies.pi0.configuration_pi0 import PI0Config
from lerobot.processor import (
    AddBatchDimensionProcessorStep,
    ComplementaryDataProcessorStep,
    DeviceProcessorStep,
    DimensionSelectorActionStep,
    DimensionSelectorObservationStep,
    NormalizerProcessorStep,
    PolicyAction,
    PolicyProcessorPipeline,
    ProcessorStep,
    ProcessorStepRegistry,
    RenameObservationsProcessorStep,
    TokenizerProcessorStep,
    UnnormalizerProcessorStep,
)
from lerobot.processor.converters import policy_action_to_transition, transition_to_policy_action
from lerobot.utils.constants import POLICY_POSTPROCESSOR_DEFAULT_NAME, POLICY_PREPROCESSOR_DEFAULT_NAME


@ProcessorStepRegistry.register(name="pi0_new_line_processor")
class Pi0NewLineProcessor(ComplementaryDataProcessorStep):
    """
    确保任务描述字符串以换行符结尾。
    
    这个处理步骤是为了兼容 PaliGemma tokenizer，它期望文本提示末尾有换行符。
    """

    def complementary_data(self, complementary_data):
        if "task" not in complementary_data:
            return complementary_data

        task = complementary_data["task"]
        if task is None:
            return complementary_data

        new_complementary_data = dict(complementary_data)

        # 处理字符串和字符串列表
        if isinstance(task, str):
            if not task.endswith("\n"):
                new_complementary_data["task"] = f"{task}\n"
        elif isinstance(task, list) and all(isinstance(t, str) for t in task):
            new_complementary_data["task"] = [t if t.endswith("\n") else f"{t}\n" for t in task]

        return new_complementary_data

    def transform_features(
        self, features: dict[PipelineFeatureType, dict[str, PolicyFeature]]
    ) -> dict[PipelineFeatureType, dict[str, PolicyFeature]]:
        return features


def make_pi0_pre_post_processors_with_dimension_selector(
    config: PI0Config,
    dataset_stats: dict[str, dict[str, torch.Tensor]] | None = None,
    action_start_dim: int = 0,
    action_end_dim: int = 7,
    obs_start_dim: int = 0,
    obs_end_dim: int = 7,
) -> tuple[
    PolicyProcessorPipeline[dict[str, Any], dict[str, Any]],
    PolicyProcessorPipeline[PolicyAction, PolicyAction],
]:
    """
    构建带有维度筛选功能的 PI0 预处理和后处理管道。
    
    这个函数演示如何在标准的 PI0 处理器中添加维度筛选步骤。
    
    预处理管道的步骤顺序：
    1. 重命名特征 (RenameObservationsProcessorStep)
    2. **筛选 observation 维度** (DimensionSelectorObservationStep) - 新增
    3. **筛选 action 维度** (DimensionSelectorActionStep) - 新增
    4. 添加批次维度 (AddBatchDimensionProcessorStep)
    5. 添加换行符 (Pi0NewLineProcessor)
    6. 文本标记化 (TokenizerProcessorStep)
    7. 移动到设备 (DeviceProcessorStep)
    8. 归一化 (NormalizerProcessorStep)
    
    后处理管道的步骤：
    1. 反归一化 (UnnormalizerProcessorStep)
    2. 移动到CPU (DeviceProcessorStep)
    
    Args:
        config: PI0 策略的配置对象
        dataset_stats: 用于归一化的统计信息字典
        action_start_dim: action 的起始维度索引（包含）
        action_end_dim: action 的结束维度索引（不包含）
        obs_start_dim: observation 的起始维度索引（包含）
        obs_end_dim: observation 的结束维度索引（不包含）
        
    Returns:
        包含配置好的预处理器和后处理器的元组
        
    示例：
        # 只使用前7维（从14维中）
        preprocessor, postprocessor = make_pi0_pre_post_processors_with_dimension_selector(
            config=my_config,
            dataset_stats=my_stats,
            action_start_dim=0,
            action_end_dim=7,  # 只取前7维
            obs_start_dim=0,
            obs_end_dim=7,     # 只取前7维
        )
    """

    # 构建预处理步骤
    input_steps: list[ProcessorStep] = [
        # 1. 重命名观测（与预训练模型保持一致）
        RenameObservationsProcessorStep(rename_map={}),
        
        # 2. 筛选 observation 维度 - 在归一化之前进行，这样归一化只作用于筛选后的数据
        DimensionSelectorObservationStep(
            start_dim=obs_start_dim,
            end_dim=obs_end_dim,
            observation_key="observation.state"  # 默认是 "observation.state"
        ),
        
        # 3. 筛选 action 维度 - 在归一化之前进行
        DimensionSelectorActionStep(
            start_dim=action_start_dim,
            end_dim=action_end_dim,
        ),
        
        # 4. 添加批次维度
        AddBatchDimensionProcessorStep(),
        
        # 5. 为 PaliGemma tokenizer 添加换行符
        Pi0NewLineProcessor(),
        
        # 6. 文本标记化
        TokenizerProcessorStep(
            tokenizer_name="google/paligemma-3b-pt-224",
            max_length=config.tokenizer_max_length,
            padding_side="right",
            padding="max_length",
        ),
        
        # 7. 移动到指定设备
        DeviceProcessorStep(device=config.device),
        
        # 8. 归一化（注意：此时 action 和 observation 已经是筛选后的7维了）
        NormalizerProcessorStep(
            features={**config.input_features, **config.output_features},
            norm_map=config.normalization_mapping,
            stats=dataset_stats,
        ),
    ]

    # 构建后处理步骤
    output_steps: list[ProcessorStep] = [
        # 1. 反归一化
        UnnormalizerProcessorStep(
            features=config.output_features,
            norm_map=config.normalization_mapping,
            stats=dataset_stats
        ),
        
        # 2. 移动到 CPU
        DeviceProcessorStep(device="cpu"),
    ]

    return (
        PolicyProcessorPipeline[dict[str, Any], dict[str, Any]](
            steps=input_steps,
            name=POLICY_PREPROCESSOR_DEFAULT_NAME,
        ),
        PolicyProcessorPipeline[PolicyAction, PolicyAction](
            steps=output_steps,
            name=POLICY_POSTPROCESSOR_DEFAULT_NAME,
            to_transition=policy_action_to_transition,
            to_output=transition_to_policy_action,
        ),
    )


# 使用示例
if __name__ == "__main__":
    """
    这个示例展示如何在实际训练中使用维度筛选处理器。
    
    要在你的训练脚本中使用，你需要：
    1. 修改 processor_pi0.py 中的 make_pi0_pre_post_processors 函数
    2. 添加 DimensionSelectorActionStep 和 DimensionSelectorObservationStep
    3. 确保这些步骤在 NormalizerProcessorStep 之前执行
    """
    
    print("=" * 80)
    print("维度筛选处理器使用说明")
    print("=" * 80)
    print()
    print("如果你的数据集有 14 维 action 和 14 维 observation，")
    print("但你只想训练模型使用前 7 维，请按以下步骤操作：")
    print()
    print("1. 在 processor_pi0.py 或 processor_pi05.py 中添加导入：")
    print("   from lerobot.processor import DimensionSelectorActionStep, DimensionSelectorObservationStep")
    print()
    print("2. 在 make_pi0_pre_post_processors 函数的 input_steps 列表中，")
    print("   在 NormalizerProcessorStep 之前添加：")
    print()
    print("   input_steps = [")
    print("       RenameObservationsProcessorStep(rename_map={}),")
    print("       # 添加这两行 - 筛选维度")
    print("       DimensionSelectorObservationStep(start_dim=0, end_dim=7),")
    print("       DimensionSelectorActionStep(start_dim=0, end_dim=7),")
    print("       AddBatchDimensionProcessorStep(),")
    print("       # ... 其他步骤")
    print("   ]")
    print()
    print("3. 这样做的好处：")
    print("   - 只在需要的维度上进行归一化")
    print("   - 减少模型输入/输出的维度")
    print("   - 可以灵活选择任意维度范围，不仅限于前7维")
    print()
    print("4. 注意事项：")
    print("   - 维度筛选应该在归一化之前进行")
    print("   - 确保 dataset_stats 中的统计信息与筛选后的维度匹配")
    print("   - 如果使用预训练模型，需要确保维度匹配")
    print()
    print("=" * 80)
