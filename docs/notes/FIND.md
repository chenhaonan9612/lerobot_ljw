以 pi05 为例
在采数据时，dataset 经过的 processor 为
DeltaBoundsAndSafety
EEDeltaToAbsolute
InverseKinematicsEEToJoints
ForwardKinematicsJointsToEE

dataset 中包含很多评估不需要的 feature，

在评估时，dataset 经过的 processor 为、
输入的 processor 为
RenameObservationsProcessorStep
DimensionSelectorProcessorStep
AbsoluteToRelativeActionProcessorStep
AddBatchDimensionProcessorStep
NormalizerProcessorStep
Pi05PrepareStateTokenizerProcessorStep
TokenizerProcessorStep
DeviceProcessorStep

输出的 processor 为
UnnormalizerProcessorStep
RelativeToAbsoluteActionProcessorStep
DeviceProcessorStep

在评估时，输入的 action 的维度要比输出的 action 维度多，因为经过了 DimensionSelectorProcessorStep
所以在添加 policy 输出的 action 时，就不能添加到 dataset 中，因为输出的 action 的维度和 dataset 的 feature 不匹配
action_frame = build_dataset_frame(dataset.features, action_values, prefix=ACTION)
frame = {**observation_frame, **action_frame, "task": single_task}
dataset.add_frame(frame)

DimensionSelectorProcessorStep 不能在 record 中使用，因为要记录全很多信息。
