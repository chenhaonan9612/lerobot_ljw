# RoPE：旋转位置编码的原理

## 1. 一句话理解

RoPE（Rotary Position Embedding，旋转位置编码）的核心不是把"位置向量"直接加到 token embedding 上，而是：

**把向量的每一对维度看成一个二维平面上的点，然后按位置对它做旋转。**

这样设计的关键结果是：

**注意力分数会天然地依赖相对位置，而不是只依赖绝对位置。**

---

## 2. 从二维向量开始

先只看一个二维向量：

$$
x =
\begin{bmatrix}
x_1 \\
x_2
\end{bmatrix}
$$

如果这个 token 位于位置 $m$，RoPE 会把它旋转角度 $m\theta$：

$$
R(m\theta)=
\begin{bmatrix}
\cos(m\theta) & -\sin(m\theta) \\
\sin(m\theta) & \cos(m\theta)
\end{bmatrix}
$$

旋转后的向量是：

$$
x^{(m)} = R(m\theta)x
$$

这里：

- $m$ 是 token 在序列中的位置
- $\theta$ 是这一对维度对应的基础频率

也就是说，位置越靠后，旋转角度越大。

---

## 3. 为什么这和注意力很匹配

Transformer 注意力的核心是 query 和 key 的点积：

$$
\text{score}(m,n)=q_m^\top k_n
$$

如果对 query 和 key 都施加 RoPE，那么位置 $m$ 和位置 $n$ 的注意力分数变成：

$$
\text{score}_{\text{rope}}(m,n)=
(R(m\theta)q)^\top (R(n\theta)k)
$$

利用旋转矩阵的性质：

$$
R(a)^\top R(b)=R(b-a)
$$

可以得到：

$$
(R(m\theta)q)^\top (R(n\theta)k)
= q^\top R((n-m)\theta)k
$$

这一式子非常关键，因为它说明：

**RoPE 后的注意力分数只依赖 $n-m$，也就是相对位置。**

这正是语言建模需要的性质。
例如"前一个词""后两个词""相隔 10 个 token"这种关系，本质上都是相对位置关系。

---

## 4. 一个具体数值例子

设：

$$
q=
\begin{bmatrix}
1 \\
0
\end{bmatrix},
\quad
k=
\begin{bmatrix}
1 \\
0
\end{bmatrix},
\quad
\theta=\frac{\pi}{6}
$$

假设 query 在位置 $m=1$，key 在位置 $n=3$。

那么：

$$
R(\theta)q =
\begin{bmatrix}
\cos\theta \\
\sin\theta
\end{bmatrix}
$$

$$
R(3\theta)k =
\begin{bmatrix}
\cos 3\theta \\
\sin 3\theta
\end{bmatrix}
$$

点积为：

$$
\cos\theta \cos 3\theta + \sin\theta \sin 3\theta
= \cos(3\theta-\theta)
= \cos(2\theta)
$$

代入 $\theta=\pi/6$：

$$
\cos(2\theta)=\cos(\pi/3)=\frac{1}{2}
$$

现在把位置改成 $m=4, n=6$。虽然绝对位置变了，但相对距离仍然是 2，所以：

$$
\text{score}_{\text{rope}}(4,6)=\cos((6-4)\theta)=\cos(2\theta)=\frac{1}{2}
$$

这说明：

**只要相对距离相同，RoPE 编码后的这部分位置关系就保持一致。**

---

## 5. 为什么旋转能保留相对位置信息

旋转本质上是在改变向量的"相位"。

可以把二维向量理解为一个朝向某个方向的箭头：

- 第 0 个位置：不转
- 第 1 个位置：转一点
- 第 2 个位置：再多转一点
- 第 10 个位置：转得更多

当 query 和 key 做匹配时，真正影响点积的不是"各自的绝对朝向"，而是"它们之间差了多少角度"。

而角度差恰好就是：

$$
(n-m)\theta
$$

所以 RoPE 非常自然地把绝对位置变换成了注意力中的相对位移。

---

## 6. 高维向量中怎么做

真实模型里的向量不是二维，而是 $d$ 维。

RoPE 的做法是把维度两两分组：

$$
(x_1,x_2), (x_3,x_4), (x_5,x_6), \dots
$$

每一对都执行二维旋转，但每一对使用不同的频率：

$$
\theta_i = 10000^{-2i/d}
$$

因此，第 $i$ 对维度在位置 $m$ 时的旋转角度为：

$$
m\theta_i
$$

这意味着：

- 高频维度对短距离更敏感
- 低频维度可以表达更长距离的位置信息

这和正弦位置编码里的多频率思想是相通的。

---

## 7. 四维小例子

假设一个四维向量：

$$
x = [x_1, x_2, x_3, x_4]
$$

RoPE 会把它分成两组：

- 第 1 组：$(x_1, x_2)$
- 第 2 组：$(x_3, x_4)$

设这两组对应的频率分别是 $\theta_1$ 和 $\theta_2$，那么位置 $m$ 上编码后：

$$
x^{(m)} =
\big[
R(m\theta_1)(x_1,x_2),
R(m\theta_2)(x_3,x_4)
\big]
$$

写开后就是：

$$
\begin{aligned}
x_1' &= x_1\cos(m\theta_1)-x_2\sin(m\theta_1) \\
x_2' &= x_1\sin(m\theta_1)+x_2\cos(m\theta_1) \\
x_3' &= x_3\cos(m\theta_2)-x_4\sin(m\theta_2) \\
x_4' &= x_3\sin(m\theta_2)+x_4\cos(m\theta_2)
\end{aligned}
$$

所以本质上，RoPE 不是加法，而是对不同频率子空间分别做旋转。

---

## 8. 与绝对位置编码的区别

传统绝对位置编码一般写成：

$$
h_m = e_m + p_m
$$

其中：

- $e_m$ 是 token embedding
- $p_m$ 是位置 embedding

这种方法是把位置直接加到表示里。

而 RoPE 的方式是：

- 不直接把位置加到 embedding 上
- 而是在计算 attention 前，对 $q$ 和 $k$ 做位置相关旋转

因此二者的差别可以概括为：

- 绝对位置编码：把"位置"当成附加信息加进去
- RoPE：把"位置"编码成向量间的相位关系

RoPE 的优势通常在于：

- 更自然地建模相对位置
- 和点积注意力结构匹配得更紧
- 对长上下文外推通常更友好

---

## 9. 复数视角：最简洁的理解

如果把二维向量 $(x_1, x_2)$ 写成复数：

$$
z = x_1 + i x_2
$$

那么位置 $m$ 上的 RoPE 就可以写成：

$$
z^{(m)} = z \cdot e^{i m \theta}
$$

也就是给复数乘上一个相位因子。

如果 query 和 key 分别位于位置 $m$ 和 $n$，那么它们之间的位置关系会体现为：

$$
e^{i m \theta} \cdot e^{-i n \theta}
= e^{i(m-n)\theta}
$$

这里再次只剩下相对位移 $m-n$。

所以也可以把 RoPE 理解为：

**在复平面中，按位置给向量乘一个旋转相位。**

---

## 10. 总结

RoPE 最核心的数学关系是：

$$
(R_m q)^\top (R_n k)=q^\top R_{n-m}k
$$

它说明了：

1. 每个位置都会对应一个旋转角度
2. query 和 key 的匹配结果只依赖相对位置差
3. 这种结构与 Transformer 的点积注意力天然兼容

因此，RoPE 的本质可以概括为：

**用旋转把绝对位置编码进向量的相位里，从而让注意力自动感知相对位置。**

---

## 11. 一个简短直觉版

如果把每个 token 的表示看成一个会随位置转动的指针，那么：

- 位置越靠后，指针转得越多
- query 和 key 交互时，模型真正看到的是两个指针之间的夹角差
- 夹角差正对应相对位置信息

这就是为什么 RoPE 在现代大语言模型中非常常见。
