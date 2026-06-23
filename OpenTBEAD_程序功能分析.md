# OpenTBEAD 滚动轴承瞬态动力学程序 — 功能分析与记录

> 分析对象：`C:\Users\231\Desktop\OPENBEARD`（Julia 包 `OpenTBEAD` v0.9.0，作者 Yuxin Lu）
> 代码规模：约 11,800 行 Julia（`src/` 下 33 个 `.jl` 文件）+ 1 个 Python 验证脚本
> 程序自述：*"Angular-contact / Deep-groove ball bearing Orbital Rolling Element dynamics — Julia refactoring of ADORE_V2 Python code"*

---

## 1. 程序是做什么的

OpenTBEAD 是一个**角接触/深沟球轴承的瞬态（时域）多体动力学仿真器**。它在给定外载荷、转速、润滑与热边界条件下，用刚体动力学 + 弹流润滑（EHL）+ 牵引摩擦 + 集总热网络的耦合模型，对轴承内部每一个**滚动体、保持架、内圈**进行时间步进积分，求解它们的完整三维运动，并输出接触载荷、油膜厚度、牵引力、自旋/打滑、发热、温升、保持架涡动等工程量。

它对标的是 Pradeep Gupta 的商业软件 **ADORE**（Advanced Dynamics Of Rolling Elements）。仓库里 `AdoreQS_Windows/` 目录就是 **ADORE-QS 8.50**（准静态版的 Windows 可执行程序 + Java 输入界面 + 球/圆柱/圆锥/调心滚子轴承的测试算例），作为本程序的**对标验证基准**——源码注释中反复出现"validated against ADORE-QS 8.50"。

典型用途：
- 高速轴承（如航空发动机主轴承）的滚动体打滑、保持架稳定性、发热与温升分析；
- 接触载荷分布、接触角变化、油膜厚度、牵引系数的瞬态演化；
- 局部缺陷（剥落/spall）激励下的振动响应（带实验故障数据集对标）。

---

## 2. 总体架构（分层 DOD 设计）

主模块 [src/OpenTBEAD.jl](src/OpenTBEAD.jl) 按 7 层依次 `include`，层间单向依赖，是典型的"数据导向设计"（Data-Oriented Design）：

| 层 | 目录 | 职责 |
|---|---|---|
| 1. 配置 | `Config/` | 不可变结构体（几何/材料/润滑/牵引/保持架/热/积分器/仿真配置）、参数校验、TOML 解析 |
| 2. 物理 | `Physics/` | **无状态纯函数**：赫兹接触、EHL 膜厚、牵引、搅油拖曳、滚动阻力、热导、运动学、保持架引导 |
| 3. 变换 | `Transforms/` | 四元数运动学、坐标系旋转 |
| 4. 尺度 | `Scales/` | 无量纲化 |
| 5. 准静态 | `QuasiStatic/` | 4Z+5 自由度 Jones-Harris 平衡求解（提供初始条件） |
| 6. 动力学 | `Dynamics/` | SoA 状态向量、ODE 右端项核、仿真驱动器、稀疏 Jacobian |
| 7. 输入输出 | `IO/` | HDF5 持久化、后处理提取、可视化 |
| + 审计 | `hamiltonian_audit.jl` | 能量/角动量/metriplectic 守恒诊断 |
| + 验证 | `Validation/` | 与实验故障数据集对标的信号指标 |

**关键设计取向**：所有进入 ODE 热循环的物理函数都写成泛型纯函数，既支持 `Float64` 又支持 `ForwardDiff.Dual`（自动微分），并且做到**零内存分配**；ENV 特性开关在 `__init__` 时一次性解析为模块级 `Ref`，热循环中只读 `Ref`（见 `refresh_runtime_flags!`）。

---

## 3. 自由度与状态向量（核心）

状态向量用 `ComponentArrays` 组织（语义化字段访问），布局见 [src/Dynamics/state.jl](src/Dynamics/state.jl)。设球数为 Z：

| 部件 | 位置 DOF | 速度 DOF | 说明 |
|---|---|---|---|
| **内圈 IR** | 5：`x, y, z, γy, γz` | 5：`vx,vy,vz,γ̇y,γ̇z` | 轴向+2 径向平动 + 2 倾斜；**自旋 ω_ir 是规定值**（非自由度），由转速+斜坡给定 |
| **保持架 Cage** | 6：`x,y,z,θ,γy,γz` | 6 | 3 平动 + 自旋 θ + 2 倾斜（完整 6 DOF 浮动） |
| **每个球 Ball** | 7：`x, r, θ, q0,q1,q2,q3` | 6：`vx,vr,θ̇,ωx,ωy,ωz` | 柱坐标位置(轴向 x/径向 r/方位角 θ) + **单位四元数姿态** + 6 速度 |
| 引导贴片 guide_patch | 3：`hy,hz,activity` | — | 分布式引导的历史/松弛状态 |
| 热节点 thermal | 6：`T_i,T_o,T_b,T_oil,T_shaft,T_hsg` | — | 集总热网络温度 |
| 热/功累加器 heat | 9：`ir,or_,b,oil,Q_amb,Cp,W_drive,W_load,W_damp` | — | 单向积分能量审计 |

**总状态数** `n_state = 40 + 13·Z`（例：Z=8 → 144 维）。

> 用四元数（而非欧拉角）表示球姿态以**避免万向节奇异**；用 Baumgarte 稳定化在右端项中连续维持 ‖q‖=1，**不用离散回调**（保护 BDF 多步法的 Nordsieck 历史矩阵）。

---

## 4. 求解流程（一次仿真的完整数据流）

驱动器 [run_simulation](src/Dynamics/driver.jl)：

```
配置(geom,mat,lub,trac,cage,config)
   │
1. create_bearing_hertz   → 内/外圈赫兹接触常数 (Hertz precompute)
2. Scales(geom, h_inner)  → 特征尺度 (长度=球半径, 力=内圈赫兹刚度…)
3. solve_quasi_static     → 4Z+5 Jones-Harris 平衡 (满速, 标定 K_hertz/阻尼/热导)
4. build_params           → ODEParams (全部无量纲)
5. init_state → nondim_state → u0  (由准静态解装配初值; 若有斜坡则在 0 RPM 重解一次)
6. ODEProblem + solve(QNDF) → 自适应隐式刚性积分, saveat=dt_output
7. SimResult(t[s], u_matrix, scales, params, axes, retcode)
```

- **默认积分器 `QNDF(autodiff=false)`**（准定步长 BDF，复用 Jacobian），比 `Rodas5` 快 ~7-9×；可选 `Rodas5/FBDF/Tsit5` 等。
- 支持**冷启动**（由准静态平衡装配）和**热启动**（`u_start` 传入已有状态）。
- 转速用 **C³ 平滑斜坡** `r(s) = 35s⁴-84s⁵+70s⁶-20s⁷`（端点速度/加速度/加加速度均为零），亦可由外部 CSV 提供 ω_ir(t) 历史。

---

## 5. 物理模型详解（Physics 层）

### 5.1 赫兹接触 [hertz.jl](src/Physics/hertz.jl)
- 椭圆积分 K(m), E(m) 用 **Abramowitz & Stegun 多项式近似**（~1e-10 精度，比 Elliptic.jl 快 50-100×）。
- `hertz_F_of_k` + `solve_kappa_bisection`：由曲率差 F(ρ) 二分求接触椭圆率 κ。
- 载荷-变形关系：**Q = Υ·δ^{3/2}**（Υ 即 `Upsilon` 刚度系数）。
- `hertz_runtime_contact`：在**瞬时接触角**下重算 Υ、椭圆半轴 a,b、Σρ、E(m)——接触角随运动变化，刚度也随之变。
- **光滑化（为隐式 ODE 可微性）**：
  - `smooth_max_zero`（C¹ 三次 Hermite 趾部）保证 δ≤0 时严格无力、δ≥ε 时精确赫兹；
  - `smooth_contact_load_with_damping`：赫兹弹性力 + **挤压油膜阻尼**（squeeze-film，Hunt-Crossley 型），含**抗粘附截断**（分离时不许出现拉力），并保证耗散功率 P_diss ≥ 0；
  - `smooth_hertz_potential`：与接触力严格一致的弹性势能（5 点 Gauss-Legendre + 解析尾部），供能量审计用。

### 5.2 弹流润滑 EHL [ehl.jl](src/Physics/ehl.jl)
- 黏度：`viscosity` 指数式 + `roelands_viscosity`（Roelands 压黏，GPa 级压力下数值稳定）。
- 膜厚：**Hamrock-Dowson** 中心膜厚 `film_thickness_hd`（h/R=2.69·U^0.67·G^0.53·…·W^−0.067）与最小膜厚 `film_thickness_hd_min`（3.63·U^0.68·…）。
- 热修正两套：内联 Cheng 式 `thermal_correction`，或 **Harris-Kotzalas/ADORE 热减薄因子** `thermal_reduction_film`（与 ADORE-QS 8.50 逐接触对标到 5 位小数）。
- **卸载门控**：H-D 在 W→0 时发散，故对未接触（Q→0）的接触做 C∞ 平滑门控，避免虚假厚膜。
- 膜参数 **Λ = h_min/σ**（σ 为复合粗糙度）作为混合润滑判据。

### 5.3 多重网格 EHL 求解器 [ehl_multigrid_fmg.jl](src/Physics/ehl_multigrid_fmg.jl) + [ehl_correction_table.jl](src/Physics/ehl_correction_table.jl)
- 真正的 **FMG-FAS 全多重网格**（Venner-Lubrecht）求解二维点接触 **Reynolds 方程**：线松弛光滑子、全权重限制、双线性延拓、FAS 非线性粗网格、**每层 2D-FFT 弹性变形核**、外层载荷平衡。
- 用途：**离线**生成修正系数表 φ(U, W, κ)，运行时 `film_thickness_2d_multigrid` 把 H-D 解乘以三线性插值的 φ，把工程经验公式校正到数值精度。

### 5.4 牵引/摩擦 [traction.jl](src/Physics/traction.jl)
TEHD（热弹流）局部剪切模型 `integrate_tehd_contact_force`，在赫兹椭圆上做 **5×8 混合极坐标积分**（径向 5 点 GL × 周向 8 点周期梯形），每个积分点：
- 等温剪应力三选一：**SKF 四参数曲线** κ=(A+Bu)e^{−Cu}+D ／ **Ree-Eyring** τ₀·asinh(ηγ̇/τ₀) ／ **Carreau-Yasuda** 广义牛顿（ADORE 用的"实测流变"类）；
- **Bair-Winer 极限剪应力(LSS)截断**；
- **Archard/Jaeger 闪温** + **Nahme 热软化**（预测-校正两步）；
- **混合润滑边界混合**：权重 w_b=erfc(Λ/√2)（高斯粗糙度越界概率）；
- **超低速正则化** tanh(v/v_ref)，v_ref=3e-4（关键：否则 v→0 时牵引截距是阶跃，向 Jacobian 注入 δ 函数使 BDF 步长崩到 1e-9 s）。

输出：滚动/侧向牵引力、**自旋摩擦力矩**（Harris：M=3/8·μQa·E(m)）、**Heathcote 差速滚动阻力**、偏航力矩、滑动/自旋发热。

### 5.5 搅油与拖曳 [drag_churning.jl](src/Physics/drag_churning.jl)
- 球绕轨道平动的**气动阻力**（Re 相关阻力系数 C_D=24/Re+6/(1+√Re)+0.4）；
- 球自旋的 **3D 黏性搅油力矩**（层流/湍流 sigmoid 混合）；
- **Palmgren/SKF 黏性摩擦力矩** M_v=0.8·f_v·(ν·n)^{2/3}·d_m³（DGBB 取 f_v≈2），按球均分为切向阻力；
- 油气混合物**等效密度** ρ_eff=ρ_oil·fill+ρ_air·(1−fill)。

### 5.6 滚动阻力 [rolling_resistance.jl](src/Physics/rolling_resistance.jl)
Palmgren 滚动阻力力矩/功率 M_rr=f₀·1e-7·(νn)^{2/3}·d_m³（独立的整轴承经验估算）。

### 5.7 保持架引导 [pilot.jl](src/Physics/pilot.jl)
保持架引导面（pilot land）与内/外圈的接触：
- 法向 **Hunt-Crossley**（k·pen^{1.5} 弹性 + 正比于法向力的阻尼）+ 库仑摩擦（Karnopp 式 C∞ 正则化）；
- 引导面有限宽度产生**抗倾覆角刚度**（Winkler 基础）；
- 多种引导模型（ENV 开关）：单面 / **双面引导**（dual guide）/ **分布式引导**（沿周向/轴向铺 ntheta×nx 个接触点）/ **接触贴片+历史**（patch history，热点跟踪）；可选**引导油膜剪切**。

### 5.8 集总热网络 LPTN [thermal_conductance.jl](src/Physics/thermal_conductance.jl)
**6 节点**：内圈 T_i、外圈 T_o、球 T_b、油 T_oil、轴 T_shaft、壳体 T_hsg。
- 热导自动算（`G_mode="auto"`）：EHL 油膜导热 `G_film=k·πab/h`、Ranz-Marshall 球-油对流、Fourier 套圈→轴/壳传导、表面自然对流；也可 TOML 手动给定。
- 闪温 `flash_temperature`（Jaeger 移动热源，Peclet 数分高/低速）。
- 与动力学**双向耦合**：发热源来自接触滑动/自旋/搅油/阻尼；温度反过来改黏度（μ₀ 随 T）和**热膨胀**（CTE）改变游隙/接触。

### 5.9 运动学 [kinematics.jl](src/Physics/kinematics.jl)
最重的物理核 `compute_ball_tehd_kinematics`：装配单球瞬时接触状态——接触角、接触点位置、卷吸速度 u_entrain、滚动速度 u_roll、滑动速度、相对自旋 ω_spin、相对滚动 ω_roll，再调用 EHL 与牵引模型，返回 ~80 个量的 NamedTuple（力、力矩、滑移、膜厚、发热）。`build_kinematic_context` 预算所有套圈状态与温变黏度。

---

## 6. 动力学核心（Dynamics 层）

### 6.1 单球受力 [ball_kernel.jl](src/Dynamics/ball_kernel.jl)
`evaluate_single_ball`：一个球受到的全部力/力矩——内/外圈赫兹法向力、牵引力（轴/径/切）、自旋/滚动/偏航力矩、搅油力矩、阻力、**保持架兜孔接触**（含严格解析 Jacobian 的距离函数 + Hunt-Crossley + 摩擦，转置 Jacobian 把力回分给球与保持架），再组装为球的平动/转动加速度和四元数导数；同时输出对内圈、对保持架的反作用力与各路发热。

### 6.2 总右端项 [kernel.jl](src/Dynamics/kernel.jl)
`ode_rhs!`（被积分器反复调用的热点）：
1. `build_kinematic_context`；
2. 遍历 Z 个球，累加对内圈/保持架的合力合力矩、各节点发热；
3. 保持架引导力（按 ENV 选单/双/分布式模型）；
4. 施加外载荷（F_a/F_r、M_y/M_z、重力）；
5. 组装内圈（5 DOF，含陀螺交叉项）、保持架（6 DOF）、各球（13 DOF）的导数；
6. **6 节点 LPTN** 瞬态温度方程；
7. **9 个能量累加器**（驱动功 W_drive、外载功 W_load、阻尼耗散 W_damp、各节点发热、对环境散热 Q_amb、储热 Cp）。
可选 `RHS_SANITY` 硬校验、`isoutofdomain` 软域守卫。

### 6.3 参数装配 [params.jl](src/Dynamics/params.jl) / [params_types.jl](src/Dynamics/params_types.jl)
`build_params` 把所有维度量无量纲化并预算（几何、质量惯量、赫兹常数、润滑、牵引系数、**逐模态阻尼**（按临界阻尼比 ζ 由 K_hertz 算）、保持架、载荷、尺度、热网络、缺陷）打包成不可变 `ODEParams`。内圈惯量按**套圈环形实体**（raceway-anchored annulus）算，并支持**离心环膨胀** δr★=cf·ω★²（对标 ADORE-QS 的零配合游隙塌缩）。

### 6.4 稀疏 Jacobian [jacobian_sparsity.jl](src/Dynamics/jacobian_sparsity.jl)
RHS Jacobian 是"箭头形"（球之间不耦合，但内圈/保持架/热行依赖所有球），约 5% 稠密。`build_sparse_jac` 在短试算轨迹上数值探测稀疏模式，`greedy_column_color` 贪心列着色（Z=10 时 ~65 色），配合 QNDF 再加速 ~1.3-1.7×。

---

## 7. 准静态求解器 [QuasiStatic/solver.jl](src/QuasiStatic/solver.jl)

`solve_quasi_static`：经典 **Jones-Harris 4Z+5 自由度**轴承平衡。
- 未知量：每球 4 个（外圈接触点 X₁,X₂ + 内/外接触变形 δ_i,δ_o）共 4Z，外加 5 个整体位移（轴向 δ_a、两径向 δ_ry/δ_rz、两弯矩对应 M_y/M_z）。
- 方程：5 个整体力/力矩平衡 + 每球 2 个几何闭合 + 每球 2 个接触三角形力平衡（含离心力 F_c、陀螺力矩 M_g、套圈控制 race control）。
- 用 **NonlinearSolve.jl 的 Levenberg-Marquardt**（有限差分 Jacobian）求解；残差按载荷尺度归一化到 O(1)。
- 可选 `gyro_factor=0` 复现 ADORE-QS（平衡中忽略陀螺力矩）、静态/离心游隙膨胀。
- 输出 `QuasiStaticResult`：逐球 δ、Q、接触角 α、最大接触应力 σ_max、离心力、陀螺力矩、自转/公转速度 ω_R/ω_m、姿态角 β 等——既做动力学初值，又用于标定热导/阻尼。

---

## 8. 无量纲化 [Scales/nondim.jl](src/Scales/nondim.jl)

特征尺度（Gupta 第 6 章）：长度 L₀=球半径，力 Q₀=内圈赫兹刚度 Υ·L₀^{3/2}，时间 T₀=√(m/(Υ√L))，并派生速度/角速度/力矩/惯量/刚度尺度。目的：把 nm 级位移、GPa 级应力、kHz 级频率统一到 O(1)，**改善刚性 ODE 的数值条件**（注释强调过紧的 atol 会把步长钉在噪声底而拖慢 40×）。

---

## 9. 能量 / 角动量 / Metriplectic 审计（亮点）[hamiltonian_audit.jl](src/hamiltonian_audit.jl)

这是本程序区别于普通轴承动力学代码的**物理正确性自检系统**，三套独立审计：

1. **能量闭合**：E_kin + V_Hertz + V_cage + E_therm + W_ext 守恒，闭合误差 `ΔE_mech − ΔW_ext + ΔH_gen ≈ 0`（应到机器精度）。
2. **角动量审计**（Noether）：总角动量（球公转+自旋、内圈、保持架，含陀螺交叉项）变化率 = 外力矩冲量。
3. **Metriplectic 分解**：把动力学写成 `ż = {z,H} + [z,S]`（Poisson 保守括号 + metric 耗散括号），逐力分为**保守/陀螺/耗散**三通道，并验证：保守功=−dV/dt、陀螺功=0、**每条耗散通道功率 ≤ 0**（第二定律逐通道审计 `dissipation_channel_audit`，能定位是哪条通道在注入能量）。
   - **Item #1b 功率残差**：用积分器自己的 du 算 dT_kin/dt（含曲线坐标度规的几何项 m·R·v_r·θ̇²），与力功率账对比——能抓出普通审计看不见的**坐标系/Coriolis 记账 bug**。
- 可选 `OPENTBEAD_ENERGY_MONITOR_CSV`：每个被接受积分步记录守恒量 C 与 dt，定位 dt 崩溃/物理漂移到步级分辨率。

---

## 10. 输入 / 输出（IO 层）

- **配置输入** [Config/parser.jl](src/Config/parser.jl)：`load_simulation_config` 读 TOML（几何可引用 `inputs/bearings.toml` 预设目录；润滑、牵引、保持架、积分器、搅油、热、缺陷、操作工况均可配），支持旧 4 节点热网络的向后兼容映射。
- **后处理** [IO/postprocess.jl](src/IO/postprocess.jl)：~25 个 `extract_*` 函数从结果重建工程量——接触载荷/角度/变形、油膜厚度、牵引系数/力、自旋速度与**滚滑分解**、逐球发热分解、保持架转速比/涡动/倾斜、内圈/球轨道、温度、**能量守恒审计**、热预算、接触诊断、机械量序列与**物理一致性体检** `validate_physics_result`。
- **逐球场输出** [field_output.jl](src/Physics/field_output.jl)：`BallFieldOutput` 每球记录 45 个诊断场（Q、α、δ、a/b、滑动/卷吸速度、膜厚、κ、牵引力、自旋矩、阻力、搅油矩、ω 分量、发热分项、兜孔力等）。
- **持久化** [IO/persistence.jl](src/IO/persistence.jl)：`OutputBuffer` 环形缓冲增量写 HDF5；`export_result_hdf5` 导出结构化富档案（分组：inner_race/cage/ball_kinematics/contact/ehl/moments/heat_generation/thermal/spin_decomposition/energy_balance/ball_omega）；`export_plot_data_hdf5` 导出绘图仪表板数据（含审计结果）。
- **实时监控**：`OPENTBEAD_MONITOR_STREAM` 每步打印一行 `DATA …`（内圈位移、保持架转速比、球自旋、温度），供外部 GUI（"OpenBEARD/CAE"作业监视器）实时绘图。

---

## 11. 缺陷（故障）建模与实验对标 [Validation/](src/Validation/)

- **局部剥落 spall**（`DefectConfig`/`DefectParams`）：内/外圈上 C¹ 凸包 B(τ)=depth·(1−τ²)²，且挤压阻尼器能感知缺陷边缘扫掠率（边缘冲击是主要接近率）——用于故障激励振动仿真。
- **实验数据集加载** [dataset_loaders.jl](src/Validation/dataset_loaders.jl)：DIRG、HIT-twins、UORED 三套轴承故障振动公开数据集。
- **信号指标** [metrics.jl](src/Validation/metrics.jl)：峰峰值、RMS、偏度、**峭度**（>3 指示冲击性故障）、DTW 时间规整距离、（占位的）Fréchet 距离与包络谱。
- [spectral_validation.py](src/Validation/spectral_validation.py)：Python 频谱/包络谱验证脚本（故障特征频率）。

---

## 12. 数值稳健性主题（贯穿全代码）

为让**隐式刚性求解器（FBDF/QNDF）**能跑得动，几乎每个接触/摩擦/门控都被刻意 C¹/C∞ 光滑化：

- 接触趾部 `smooth_max_zero`（三次 Hermite）、门控用 δ_sm/δ；
- 摩擦用 `tanh(|v|·k)/√(v²+v_reg²)`（v_reg=3e-4）替代 v/|v|，避免二阶导尖峰污染 Jacobian；
- 牵引超低速正则化 v_ref=3e-4（消除 v→0 的 δ 函数）；
- 四元数 Baumgarte 连续约束（不用离散回调）；
- 分块绝对容差（位置/温度/累加器/四元数各自的 atol）；
- `hertz_ab` 给 Q 加 1e-3 N 下限（避免 Q^{1/3} 在 Q→0 处无穷导数把 Jacobian 炸到 1e23）。

源码注释里有大量"已修复"标记（IC 符号、双计发热、能量闭环、惯量高估、坐标系记账等），并均以 ADORE-QS 基准或能量审计作为回归判据——说明这是一个经过反复物理校核的工程级代码。

---

## 13. 一句话总结

> **OpenTBEAD 是一个工程级、可微、零分配的角接触球轴承全瞬态多体动力学求解器**：以 Jones-Harris 准静态平衡为初值，对 `40+13Z` 维状态（内圈 5 + 保持架 6 + 每球 13 + 引导/热/能量累加器）做无量纲化后的隐式刚性时域积分；耦合赫兹接触、Hamrock-Dowson/多重网格 EHL、TEHD 牵引、Palmgren/搅油拖曳、保持架兜孔与引导接触、6 节点 LPTN 热网络与热膨胀；并自带能量/角动量/metriplectic 守恒审计与 ADORE-QS + 实验故障数据双重验证体系。

---
*本文档由源码静态分析生成，覆盖 `src/` 全部 33 个 Julia 文件。如需对某一子系统（如多重网格 EHL、metriplectic 审计、保持架分布式引导）展开更细的公式推导或调用图，可进一步细化。*
