# 单图曝光时刻候选

Windows x64 研究工具从一张对齐的 512×512 人像生成多个候选。运行时使用本地 OpenVINO 模型和 OpenCV。控制值范围为 0 到 1，默认生成 0、0.5、1 三个候选。控制值描述该模型学到的外观顺序，无法当作照片的实际拍摄时刻。

## 构建

从该工具目录运行以下命令。参数使用 Visual Analysis 同一套 Windows SDK、MSVC、OpenCV 和 OpenVINO 目录。

```powershell
.\build.ps1 -OutputDirectory D:\Data\Build\portrait-moments `
    -OpenVinoDirectory $env:OPENVINO_DIR -OpenCvDirectory $env:OPENCV_BUILD `
    -MsvcDirectory $env:MSVC_TOOLS -WindowsSdkDirectory $env:WINDOWS_SDK
```

## 运行

模型接受 `[1,4,256,256]` 浮点数，前三个平面为 0 到 1 的 RGB，最后一个平面为控制值。输出为 `[1,3,256,256]` 浮点 RGB。测试用的本地导出在 `D:/Data/Build/visual-analysis-dev/portrait-exposure-inversion-01/cfmd-native.onnx`。模型来源和数值对照见[评测记录](../../../docs/portrait-native-paired-evaluation.md)。

将 OpenVINO `libs` 及 OpenCV `x64\vc16\bin` 目录加入 `PATH`。输入是一张已对齐的人像，输出目录使用新路径。完成全部候选后才发布目录，PNG 按控制值的参数顺序编号。

```powershell
& D:\Data\Build\portrait-moments\PortraitMoments.exe CPU `
    .\cfmd-native.onnx .\portrait.png .\candidates 0 0.5 1
```

## 从单张糊图生成四张联合训练的候选

`--refine-sequence` 以同一张 512×512 对齐糊图运行 Jin 七帧 ONNX，再用局部修复模型处理第 1、3、5、7 个位置。模型读取糊图、当前帧以及七帧的均值和变化范围，把修正量接回原始帧的脸区。输出目录有四张 PNG，顺序对应七帧模型的位置。

```powershell
& D:\Data\Build\portrait-moments\PortraitMoments.exe --refine-sequence GPU `
    .\jin-240.onnx .\set-192.onnx .\portrait.png .\candidates
```

七帧图接受 `[1,3,240,240]`，输出 `[1,21,240,240]`。修复图接受 `[1,13,H,H]`，输出 `[1,3,H,H]`，支持 `H=192` 和 `H=512`。输入、输出均为本地 FP32。192 像素修复图使用下采样观察并把修正放回 512 像素。512 像素修复图直接使用原观察，七帧以立方插值和 8 位量化对齐到同一分辨率。已验证的七帧图及 192 像素修复图分别位于 `D:/Data/Build/visual-analysis-dev/portrait-hypercut-01/jin-240.onnx` 和 `D:/Data/Build/visual-analysis-dev/portrait-unordered-refinement-01/set-192.onnx`。[训练与配对评测](../../../docs/portrait-native-paired-evaluation.md)

可在同一命令末尾重复提供 `portrait.png output`，复用已编译的两张模型图及推理请求。每张输入的四张图完整写出后单独发布，使用互不相同的新输出路径。

```powershell
& D:\Data\Build\portrait-moments\PortraitMoments.exe --refine-sequence GPU `
    .\jin-240.onnx .\signed-512.onnx .\portrait-1.png .\candidates-1 .\portrait-2.png .\candidates-2
```

可用 `--positions` 从七帧中指定输出位置。默认 `1,3,5,7`。自定义列表以逗号分隔，取值为 1 至 7，每个位置只写一次。按传入顺序编号 PNG，所有输入图共用该列表。位置描述七帧模型的输出索引。

```powershell
& D:\Data\Build\portrait-moments\PortraitMoments.exe --refine-sequence GPU `
    .\jin-240.onnx .\signed-512.onnx --positions '2,4,6' .\portrait.png .\intermediate-candidates
```


`--additional-refinement` 可重复指定其他修复模型，放在首个修复模型之后、`--positions` 之前。每张输入只运行一次七帧模型。输出按模型顺序分组，再按指定位置顺序编号。日志用 `refinement` 记录模型序号。以默认四个位置和两个模型为例，`candidate-1.png` 至 `candidate-4.png` 属于首个模型，`candidate-5.png` 至 `candidate-8.png` 属于第二个模型。同一张输入的所有结果齐全后才发布目录。

```powershell
& D:\Data\Build\portrait-moments\PortraitMoments.exe --refine-sequence GPU `
    .\jin-240.onnx .\decoder-a.onnx --additional-refinement .\decoder-b.onnx `
    .\portrait.png .\eight-candidates
```

## 联合细化两张短曝光

```powershell
& $exe --refine-exposure-pairs GPU .\jin-240.onnx .\individual-edges.onnx .\blurred.png .\seeds
```

对同一张对齐糊图运行七帧模型，以第 1、7 及第 3、5 个位置各组成一对。每对先建立同一长曝光分量，再输入有符号边缘模型。模型接收 `[1,14,192,192]`，包含两张短曝光、原糊图、七帧范围及坐标，输出 `[1,16,192,192]`。七帧范围按校准时的步骤先缩至 128 像素，再放回 192 像素。程序分别用 1.85 和 1.0 的细节强度生成两组并重新做整数曝光投影。输出编号 1 至 4 和 5 至 8 分别对应两组，各按时刻 1、3、5、7 排列。可用 `CPU` 在 CPU 上运行相同模型。多个输入可在命令末尾追加图片与输出目录对，复用同一个推理会话。

在模型路径之后添加 `--all-pairings`，可由同四个时刻另行组合 (1,3)/(5,7) 和 (1,5)/(3,7)，重新细化各对曝光。两个附加配对分别使用编号 9 至 16、17 至 24，组内仍按强度、时刻顺序编号。每张输入只运行一次七帧模型。

可再添加 `--additional-detail-levels`。程序在标准输出图之后追加原配对的两档带符号细节强度 1.40 和 2.55，各保留四个时刻。单独使用时编号为 9 至 16，与 `--all-pairings` 合用时为 25 至 32。额外图片复用原配对的模型响应，各自通过整数曝光投影。

添加 `--right-eye-detail` 可在末尾追加四张候选。脸部带符号细节以 1.40 为基础，向画面右侧眼周的 2.55 平滑过渡。四张均复用原配对的推理响应并做整数曝光投影。也可与前两个选项合用，参数顺序为 `--all-pairings --additional-detail-levels --right-eye-detail`。

添加 `--quantile-detail model.xml landmarks.onnx` 可追加 12 张候选。模型接收按行排列的 `[36864,22]` 浮点原始特征，内部完成标准化并输出三档有符号残差。程序从同一输入的原配对中计算这些特征，按顺序写出双眼细节、中高分位放大后带通微移、中分位带通微移三组。每组依次保留四个时刻。中心值与缩放系数已经在 IR 中，运行时需要 `model.xml` 和同名 `.bin`。可在该选项之前添加 `--export-paired-anchors`，将原配对的四张投影底图写在常规输出与分位候选之间，用于复核模型输入。

该步骤使用本地 ONNX。实测的有符号边缘模型 SHA-256 为 `14f802daf698fc323bccbeb1ea77afff0d387efa8523a6e06b841a2e08856fc8`。 [单图组合入口](../portrait_candidates/README.md#组合不同部位的曝光候选)

## 单张曝光图的局部对比度校正

`--exposure-contrast` 使用第 665 轮训练的灰度时序模型，在本地生成一个中间视图并校正细节。输入是单张已对齐的 512×512 BGR 图像。四个内部时刻的前后方向不确定，工具只导出一个校正后的候选。这个入口用于验证局部融合，不能单独覆盖曝光期间所有可能的外观。桌面程序没有切换到这个入口。

模型文件为 `F:/Data/Build/visual-analysis-dev/portrait-scale-trajectory-665/exposure.onnx`，SHA-256 为 `b33ff3c0f6d952120a37b36a470c16969cc51af442bdaf796d635454bc43b714`。输入为 float32 的 `[1,1,192,192]`，输出为 `[1,4,192,192]`。校正系数已编进程序，无需 Python 或网络。模型需在本机单独准备。编译时增加 `-CheckContrast` 可运行不依赖模型的数值测试。

```powershell
$graph = 'F:\Data\Build\visual-analysis-dev\portrait-scale-trajectory-665\exposure.onnx'
& .\PortraitMoments.exe --exposure-contrast CPU $graph .\portrait.png .\contrast-result
if ($LASTEXITCODE) { throw 'Exposure contrast failed' }
```

也可指定 `GPU`。一次可提供多组输入文件和输出目录，每组独立计算。输出目录必须是新路径。设备选择与处理时延见[配对评测](../../../docs/portrait-native-paired-evaluation.md)。

校正过程保留原有轮廓。程序先把四个空间变换下的预测对齐到同一时间方向，再以四个频带估计局部细节增益。增益由 70 组训练曝光图与同步参照拟合。融合时分别衡量中间视图和校正图偏离原始边缘的程度，降低局部偏差较大一侧的占比。允许边缘对比度增加。该流程没有将回放相关度转换为身份概率。

## 局部运动双候选实验

`--exposure-brackets` 使用相同的单图输入、模型、设备参数与新目录约束。输出一张或两张 PNG，顺序不代表拍摄先后或可信度。不能以输出数量判断是否覆盖真实原貌。

```powershell
& .\PortraitMoments.exe --exposure-brackets CPU $graph .\portrait.png .\brackets-result
if ($LASTEXITCODE) { throw 'Exposure bracket experiment failed' }
```

程序比较面部中频轮廓能量。中间图相对输入提升不到 30% 或输入轮廓过弱时，沿用单图。否则根据四个预测时刻估计亮度变化，优先处理相对运动最强的两个区域。用同一整数偏移做加减，在所有通道保留足够余量，保证两图均值逐像素等于中间图。这个约束没有保证它们的平均值等于原始输入。

两张图须通过两种尺度的局部差异、平移补偿后的预览差异、曝光轨迹和回放检查。检查失败时仅输出中间图。翻拍屏幕的网纹、眼镜反光、重复边缘仍可能被当成五官变化。该入口用于已对齐长曝光图的实验，未接入桌面应用。阈值选择和逐组对比见[配对评测](../../../docs/portrait-native-paired-evaluation.md)。

## 清晰人像候选实验

`--sharp-screen` 处理单张屏幕翻拍人脸，`--sharp-views` 处理单张普通曝光图或已经去过网纹的输入。两者均须使用已对齐的 512×512 图。程序不读取人像图库，不需要 Python 或网络。此处为命令行研究工具，不含桌面应用的人脸检测和对齐步骤。

```powershell
$models = 'D:\Data\Build\visual-analysis-dev'
$motion = 'F:\Data\Build\visual-analysis-dev\portrait-scale-trajectory-665\exposure.onnx'
$generator = Join-Path $models 'models\gfpgan-v1.4-fp32.onnx'
$geometry = Join-Path $models 'restoration\hr-nosa-wflw-geometry.onnx'
& .\PortraitMoments.exe --sharp-screen GPU $motion $generator $geometry .\aligned.png .\result
if ($LASTEXITCODE -eq 2) { Write-Warning 'At least one photo had no supported view.' }
elseif ($LASTEXITCODE) { throw 'Generation failed.' }
```

模型 SHA-256 见下表。

| 文件 | SHA-256 |
| --- | --- |
| exposure.onnx | b33ff3c0f6d952120a37b36a470c16969cc51af442bdaf796d635454bc43b714 |
| gfpgan-v1.4-fp32.onnx | a05c0040e64b383861810701f183b7455718313fb3a7465446cdc67b1fa7807d |
| hr-nosa-wflw-geometry.onnx | 7c155d39f979ff29d8af4801f8bfe24e94c3b4c154628f5d9aa9a53346efda66 |

也可指定 CPU。一个命令可追加多对输入文件与新输出目录。设备由命令显式选择。程序分别报告曝光、关键点、编码器与解码器使用的设备。若某张照片没有结果，退出码为 2，不为该图创建输出目录，其他图照常处理。参数、设备、图像、模型或写入错误返回 1，已完成的目录不会回滚。

按命令行顺序从 0 编号，日志中的 sample 对应输入序号。每个 sample 的输出行依次对应 candidate-1.png、candidate-2.png。branch 0 是基础视图，1 和 2 是直接生成，3 和 4 是内部特征沿两个方向变化的结果。replay 是分区留出后的灰度模糊回放相关，detail 是带通亮度的标准差，support 是眼、鼻、嘴四区的平均轮廓相关。它们不能解释为原貌概率。生成细节可能虚构。

筛选先检查每张图各个五官区域的异常纹理，再检查曝光、回放和细节。双候选还须在平移补偿后有可见差异，并在四种裁切中稳定改变至少两类五官特征。条件偏保守，可能漏掉真实变化。调试范围和局限见[配对评测](../../../docs/portrait-native-paired-evaluation.md)。

--sharp-views 和 --sharp-screen 还会逐张检查最终成图。眼区平均亮度至少为 45 时，若中心 84×39 区域内有亮度不超过 3、宽至少 28、高至少 5、面积至少占 4% 的连通黑块，则淘汰该候选，继续检查其他分支。这个经验规则针对翻拍图双眼被压黑的现象，可能误拒深色眼镜，不能判断画出的眼睛是否真实。

### 在原有曝光图上补充高频细节

普通运动模糊可以单独试用以下实验命令。输入仍为 512×512 对齐 BGR 图像。此模式只加载曝光模型和生成器。

```powershell
& .\PortraitMoments.exe --exposure-detail CPU $motion $generator .\aligned.png .\exposure-detail
```

该入口把每张清晰提案对齐到对应曝光图，依照局部轮廓方向的一致程度传递高频亮度，局部修正量减半。原有的宽尺度轮廓和色彩保留得更多，提升幅度较小。沿用曝光差异、预览、回放和清晰度筛查。有两张曝光图时，用各自未补细节的预测在正负 8 像素内确定四个区域的位移。要求补充前后对应轮廓相关至少 0.98，补充后与观测每区至少 0.75，平均至少 0.90。模糊回放不使用位移补偿。在两张曝光图之间只检查视觉差异，不做关键点变化确认，两张仍可能看起来相近。

小样本实拍复查显示，--sharp-views 虽然生成了细节，但九组都没通过清晰参照验证。--sharp-screen 的三个现场案例没有清晰原片。三种命令均处于实验阶段，不能用来确认身份。

## 从同一张模糊图筛选多路候选

下面两条实验命令分别用于普通模糊图和屏幕翻拍。输入及模型变量与上文相同，每次使用新的输出目录。可以把 CPU 换成 GPU。桌面应用不调用这两个命令。

```powershell
& .\PortraitMoments.exe --sharp-cover CPU $motion $generator $geometry .\aligned.png .\camera-result
& .\PortraitMoments.exe --sharp-screen-cover CPU $motion $generator $geometry .\aligned.png .\screen-result
```

每张图运行三次曝光预测和生成。翻拍模式首先去除网纹。以这一共同输入为准，另做两种强度的边缘轮廓调整，仅用于生成提案。日志中 branch 的 0–4、5–9、10–14 分别来自未调整、强度 1.0 和强度 1.8 的输入。对 5 取余后，0 是中心图，1 和 2 是直接生成的曝光分支，3 和 4 使用生成器的隐空间变化。

每路先检查局部伪影，所有候选都与同一个输入比对。保留下来的图两两检查平移补偿后的差异和人脸关键点，要求至少两类五官有变化。最多 15 张提案中，选出张数最多且两两通过的组合。同样张数时先比较组内最低的轮廓支持度与回放相关性乘积，再比较总和。只能留一张时优先中心图，其次直接曝光分支。全部淘汰时退出码为 2。分数只衡量图像特性，无法证明补出的五官真实。

## 按细节保留率选择曝光估计

```powershell
& .\PortraitMoments.exe --exposure-calibrated CPU $motion .\aligned.png .\calibrated
```

输入是单张 512×512 的对齐 BGR 人脸。模型变量与上文相同。命令先运行 --exposure-brackets 对应的曝光估计，再结合原图亮度及色差信息，按四个尺度预测亮度修正量。系数来自 70 组长短曝光训练对，编译在原生工具内。选择 GPU 时，OpenVINO 曝光推理在指定设备上执行，OpenCV 修正和筛选在 CPU 上执行。

一对候选使用共同的修正量，单通道最多增减 28 个灰度级。修正后，若任何一张的脸区亮度差分标准差低于原估计的 87.5%，或两个候选在平移补偿后不再满足原有的可区分条件，整组回退。该命令不会增加候选张数，也不使用清晰参照、身份图库或 GFPGAN。输出用于单图曝光研究。即使能通过自动匹配，五官仍可能模糊或与本人不同。未接入桌面默认流程。

对翻拍图可以同时试验原图引导和曝光估计引导。

```powershell
& .\PortraitMoments.exe --sharp-screen-calibrated CPU $motion $generator $geometry .\aligned.png .\screen-calibrated
```

这个命令先去网纹。分支 0–4 仍使用去纹输入做引导，5–9 用上述曝光候选的中点做引导。若只有一张估计图，就直接用它。这样共同的修正量也能传入生成器。两个分支组的回放和轮廓都使用去纹输入作参照，沿用 --sharp-screen-cover 的伪影检查、关键点复核与组合筛选。命令可能没有输出。生成的局部细节仅是推测。

### 按曝光估计保留颜色并补充生成细节

```powershell
& .\PortraitMoments.exe --sharp-projected CPU $motion $generator $geometry .\aligned.png .\projected
& .\PortraitMoments.exe --sharp-screen-projected CPU $motion $generator $geometry .\screen-projected
```

这两个实验命令使用一张已经对齐的 512×512 人脸。翻拍版先做去网纹。它们只用曝光修正后的中点引导一组 GFPGAN 草稿。每个曝光估计与对应草稿做限幅光流对齐，在 21×21 邻域估计草稿中与可见纹理重复的部分，按原有纹理和轮廓能量限制新增亮度。严重偏红且单个曝光产生多种光照假设时，沿用亮度校正和原有五官筛选，以免把眼部压黑。

输出须通过轮廓支持、模糊回放和细节检查。对两个曝光都通过的情况，先按回放相关、轮廓支持、细节强度三者乘积排序，细节项上限为 3。只有局部纹理差异和跨裁切的至少两类五官变化都成立才保留两张。单张输出没有多候选的关键点分离要求。分数衡量输入一致性和纹理强度，无法推断生成五官的真实概率。实验命令可能拒绝输出，未替换桌面应用默认流程。

### 外观变化复核与彩色预览

```powershell
& .\PortraitMoments.exe --sharp-evidence CPU $motion $generator $geometry .\aligned.png .\supported
& .\PortraitMoments.exe --sharp-color CPU $motion $generator $geometry .\aligned.png .\color
& .\PortraitMoments.exe --sharp-screen-color CPU $motion $generator $geometry .\aligned.png .\screen-color
```

三个实验命令都仅接收单张对齐图。原有投影命令和新命令在双曝光时仅解码两个直接分支，单张偏红图的多光照路径仍保留。

- `--sharp-evidence` 用于实拍。只有一张普通曝光估计时，比较已有线条和生成细节的亮暗方向及强度。两者一致时增强已有边缘，降低孤立纹理的权重。有两个曝光估计时沿用投影，并增加局部复核。双候选仍须各自通过回放、细节、眼部和轮廓检查，且在整脸平移补偿后有明显差别。两类关键点变化仍可通过。另两种情况也可通过。一种是在曝光估计和成图中均有同一项稳定的关键点变化，方向一致。另一种是在眼部和鼻口分别做双向局部对齐后仍有明显差异，且两张估计间的变化与两张成图间的变化同向、相关。
- `--sharp-color` 以 GFPGAN 的轮廓为主，局部拟合曝光估计的亮度与色彩，供查看清晰外观。保留独立的关键点复核，不使用上述局部纹理放行规则。成图可能比输入锐利很多，也可能与本人差异很大。
- `--sharp-screen-color` 先去网纹，正常彩色分支另外尝试直接使用去纹输入及其平滑版本引导生成，两者均回到去纹输入评分。出现强烈偏红的单曝光多光照分支时沿用原有亮度校正，可能输出接近灰度的候选。

`detail` 是局部细节强度，`support` 是轮廓支持，`replay` 是模糊回放相关。预览不得当作原始证据，数值也不能用作身份概率。以上命令未成为桌面默认行为。

## 局部运动估计与双候选位置修正

```powershell
.\PortraitMoments.exe --exposure-axes aligned.png
.\PortraitMoments.exe --exposure-transport CPU exposure.onnx aligned.png output
```

两条命令都只读单张对齐的 512×512 人像，可按已有命令的方式追加独立输入。位置修正也接受 GPU，曝光网络使用所选 OpenVINO 设备，局部运动估计与重采样在 CPU 上进行。

- `--exposure-axes` 每行先输出从 0 开始的输入序号，然后依次给出画面左眼、右眼、鼻、嘴的 3 个数。依次为运动轴角度（弧度，图像坐标向右为 0，向下为正，正反相差 π 等价）、估计移动长度（对齐图像素）和方向响应强度。平坦区域可返回全零。弱运动下方向不可靠，响应强度不能当作置信度。
- `--exposure-transport` 在 `--exposure-calibrated` 的一对候选上，按邻近区域平滑合成位移场，再根据原图梯度和两图明暗变化选取同一个时间方向。沿位移场对称移动约 5.6%，用双三次插值重采样。单候选直接保留，移动后不再能区分的双候选回退到原来两张。该模式用于比较曝光估计，输出仍需后续清晰度、输入一致性及五官差异复核。不能把时间方向用作真实顺序的证据。

拟合系数、数据范围和回归结果见[第 751 轮](../../../docs/portrait-native-paired-evaluation.md)。该实验模式尚未接入桌面应用。

## 去除局部运动引起的重复候选

```powershell
.\PortraitMoments.exe --appearance-residuals candidate-1.png candidate-2.png
```

命令接受成对的 512×512 彩色图，可以连续追加多对。每行依次是从 0 开始的图对序号、画面左眼、右眼、鼻和嘴的局部残差。命令只做 CPU 图像比较，不加载模型。残差越小，差别越容易用局部位移和对比度变化解释。单个数值不能证明两张人像相同，也不代表概率。

在曝光双候选生成及调用 `changedRegions` 的筛选步骤中，原先的差异检查通过后，再检查至少两个区域的残差是否达到 0.04。每个区域取 8 个小块，在两个尺度上共享同一位移，允许水平和垂直各 28 像素的搜索范围。计算双向匹配后取较小的中位残差。平坦区域缺乏可用纹理，不作为有变化的依据。此项筛选可能合并只改变一个局部的真实表情。诊断命令只返回残差，不代替完整候选筛选。

## 双条件清晰人像试验

```powershell
.\PortraitMoments.exe --fitted-views CPU exposure.onnx gfpgan-v1.4-fp32.onnx aligned.png output
```

同一次调用可追加多对输入文件和新输出目录。每次推断只使用当前对齐的 512×512 人像。两个模型、OpenCV 和 OpenVINO 均来自本机，推断无需 Python。可以指定 GPU。命令行显式选择设备，日志分别报告曝光模型、生成器编码器和解码器的运行设备。

- 分支 0 对输入做亮度、色偏与局部频带调整。分支 1 用同一张输入推算的末端曝光估计引导生成，水平翻转后再翻回。两路都独立求解到原输入的平滑位移，校正低频明暗。
- 每张候选都要满足回放相关度至少 0.90、双眼鼻口四区相关均值至少 0.85、单区至少 0.75、局部细节响应至少 0.85。两张都通过后，还要通过两个方向的五官差异和局部配准残差检查。外观过近时优先保留分支 0。允许全部拒绝。拒绝时会记录 rejected，整个批次返回 2，已通过的其他样本仍有输出。
- 日志中的 branch 表示生成分支。replay 是在 0 到 10 像素模糊尺度内的最佳轮廓相关度，detail 是带通亮度的标准差，support 是四个局部区域的平均相关度。分数不能解释为人物身份概率。镜框、牙齿和脸部细纹可能由生成器补出，同一输入产生的两个结果不保证对应真实出现过的两个时刻。

## 按实拍短曝光校准候选

用 `PortraitMoments.exe --level-views CPU exposure.onnx gfpgan.onnx aligned.png output` 运行研究工具。CPU 也可换为 GPU。输入为单张 512×512 的 BGR8 对齐照片，可在同一命令中追加输入和输出目录对。模型、运行库均取本地文件。原有 `--fitted-views` 仍可独立使用。

- 从输入的四个亮度频带、局部对比、梯度方向和相邻频带相关程度提取 21 个量。用 70 张训练长曝光及对应 280 帧短曝光拟合稳健回归，预测各频带的局部强度。系数保存在 level_model.h 中。训练和实测的录像编号不重叠。
- 两路生成各自对齐，按预测的局部强度限制细节增益。采用较低的亮度频带约束五官位置。对红色偏强且过暗的输入使用亮度校正，颜色不可信。
- 复用双条件生成的回放、细节和双向差异检查，输出 0 至 2 张。回放和清晰度分数不能用于推断本人身份或真实外貌概率。原生研究命令与第 758 轮诊断中的曝光候选合并实验分开评估。

## 曝光中段变化和分状态生成

```powershell
.\PortraitMoments.exe --exposure-curved CPU exposure.onnx aligned.png output
.\PortraitMoments.exe --shutter-views CPU exposure.onnx gfpgan-v1.4-fp32.onnx aligned.png output
```

两个命令均为离线研究工具。输入是单张已对齐的 512×512 彩色人像。可换用 GPU，并可连续追加多对输入文件和新输出目录。每张输入独立推理。第二条命令直接使用同一张模糊图，无需提供第一条的结果。

- `--exposure-curved` 先保留 `--exposure-transport` 的全部结果。对四个曝光估计计算外侧与内侧的均值差。在局部去掉可由端点运动和整体对比度解释的分量，用余量生成辅助双候选。两图在共同亮度范围内取相反整数偏移，均值等于校准后的中心图。先做回放、局部结构和纹理检查，再逐张与之前的结果比较。没有通过就只返回原有估计。
- `--shutter-views` 用原图以及各曝光状态分别引导 GFPGAN。每个引导只参与生成和几何拟合，细节强度目标和回放检验均来自输入图。检查回放相关度不低于 0.90，局部平均相关度不低于 0.85，单区至少 0.75，细节响应至少 0.85。允许全拒绝，返回码 2 表示某张图无合格输出。
- 通过五官变化检查后，生成图还要在至少两个区域的双向配准残差达到 0.10。选择可同时满足两两差异条件的最大子集，数量相同时优先保留最低质量较高的一组，再按总质量排序。质量依据回放、四区支持度和有上限的细节响应。日志中 branch=0 对应原图引导，其他编号是从 1 开始的曝光引导序号。
- 不把清晰度、回放分或配准残差解释为真实身份概率。多图之间的差异可能来自生成伪影，单图输出也不表示唯一解。

## 保留曝光差异的边缘修正试验

```powershell
.\PortraitMoments.exe --edge-views CPU exposure.onnx gfpgan-v1.4-fp32.onnx aligned.png output
```

使用单张已对齐的 512×512 BGR8 人像和本地模型。设备可选 CPU、GPU，后面可追加多对输入与新输出目录。此命令仅用于研究。输入亮度明显超出校准范围或暗部红色偏强时，自动沿用 `--shutter-views`。这项判定只检查色调，不能检测所有陌生拍摄条件。

- 在校准范围内，利用四个频段、45×45 窗内的亮度起伏和方向相关度，将输入、分时曝光估计和配准后的 GFPGAN 草图组合。edge_model.h 记录训练所得的系数。每个频段分别预测局部方向与对数强度比。
- 前两个曝光估计共享同一整数亮度偏移。偏移量受六个颜色值的共同范围限制，保留原始逐像素帧间差。两张都须达到 0.85 的细节响应。原始平均响应低于 1 时要求提高，其他情况要求增加至少 25%。平均静态回放和平均局部支持均须提高，合成曝光也要通过回放、局部与细节检查。
- 校准范围内 branch=0 代表直接拟合的生成图，1 到 4 为保留的曝光估计，11、12 为共同修正后的两个状态。原曝光候选已按运动轨迹做过检查，记录的单图静态回放分数可能低于 0.90。新加入的生成图还要与每个已选外观通过较严格的局部差异检查。超出校准范围时分支号沿用 `--shutter-views`。
- 输出代表可能的外观。每个数值是画面特征的自动测量，不能证明身份，不能当作概率。

## 保留清晰纹理的亮度校正试验

```powershell
.\PortraitMoments.exe --light-views CPU exposure.onnx gfpgan-v1.4-fp32.onnx aligned.png output
```

适用于与 `--edge-views` 相同的单张 512×512 BGR8 对齐人像、运行库及本地权重。可以将 CPU 换成 GPU，或在命令末尾追加更多输入和新输出目录。只作为独立研究命令。每项输入单独推理，不需要清晰参照或其他照片。

- 在边缘模型校准范围内沿用 `--edge-views`，包括原有的时间状态判断和分支编号。超出亮度范围或暗部红色偏强时，尝试三种生成条件。branch=0 是原图对比度引导，1 和 2 使用不同尺度和亮度映射。偏暗红色分支会压缩阴影反差和降低色偏，无法由此确定真实肤色。
- 平滑配准每张生成草图，用原图的低频亮度和颜色替换局部光照。若回放不通过，逐步补偿平滑亮度残差，保留清晰纹理。至少要求整脸回放相关度 0.90，四区平均 0.85，单区最低 0.75，细节响应 0.85。
- 先按回放、局部支持、限幅细节响应及补偿量选择最佳候选。第二张要求两图各自的左右眼、鼻、口相关度全部达到 0.90，同时通过五官差异和双向局部配准检查。最多两张。没有合格输出时返回码为 2。
- 打印的 replay、support 和 detail 是轮廓回放、四区支持及细节响应。高分不能证明真实外观，低清输入中的牙齿、镜框、眼睑等可能被补错。

## 在两个曝光状态中校正五官纹理

```powershell
.\PortraitMoments.exe --gradient-views CPU exposure.onnx gfpgan-v1.4-fp32.onnx aligned.png output
```

这是独立的离线研究命令。输入为单张对齐的 512×512 BGR8 人像。运行库、本地模型、CPU 或 GPU 选择、批量输入及拒绝输出的约定与 `--light-views` 相同。清晰参照仅用于事后评测。

- 超出边缘模型校准范围时沿用亮度校正。校准范围内只对分支 1 和 2 组成的双候选尝试替换。其余输出保留原有行为。
- 先把生成草图分别配准到两个曝光状态，按局部梯度强度和方向修正三个尺度的细节。分支 21、22 对应较轻的修正，31、32 对应较强的修正。个位表示原候选序号。
- 新图需通过单图检查，且整脸回放、四区平均、最弱五官区域及细节响应均有提高。两图需保持外观差异，平均图需通过曝光回放检查。优先只替换一张。未替换的时间状态仍可能只满足联合回放条件。
- 这些指标用于检查候选和输入能否吻合。它们无法给出候选为真实原貌的概率。

## 用局部结构补充人像外观

```powershell
.\PortraitMoments.exe --fit-structures training-local paired.bin
.\PortraitMoments.exe --structure-views CPU exposure.onnx gfpgan-v1.4-fp32.onnx paired.bin aligned.png output
```

两个命令都可在 Windows 本机离线运行，属于研究工具。第一个命令仅在建立特征库时运行一次。训练目录下每个子目录代表一组已对齐的 512×512 照片，包含一张长曝光 `raw.png` 及其短曝光 `1.png`、`3.png`、`5.png`、`7.png`。支持 10 至 128 组。输出指定新文件。训练来源须与评测或使用时的输入分开。

**特征库含可恢复的训练图灰度裁剪。** 仅在有权使用的本地样本上测试。勿将该文件、训练图片或输出人像随代码推送或随应用分发。实拍训练素材中眼镜、表情和光照等局部特征可能出现在生成结果中。

第二个命令以单张对齐的 BGR8 人像为观测。与 `--gradient-views` 一样支持追加多组输入、输出目录。CPU 或 GPU 选项控制 OpenVINO 的曝光和生成模型。局部匹配、形变和回放检查使用 CPU 上的 OpenCV。推理时仅加载模型及特征库，不读取训练目录或参照图。

- 左右眼共同选取样本和备选形状，鼻部与嘴部独立拟合。只传递局部亮度细节，保留输入的色彩和低频光照。
- 分支 41、42 对应两种形状。若均未能加入，优先尝试分支 44 的部分混合，再试 43 的三样本混合。原有结果保持次序不变，总数最多四张。超出边缘模型校准范围时保留原亮度分支。
- 每张新增图需通过静态回放、左右眼鼻口相关和细节强度检查。与已入选的每张图均须满足 `differentShutterViews` 的差异条件。回放和清晰度分数不能解释为真实外观概率。

## 沿运动方向生成与核对外观

```powershell
.\PortraitMoments.exe --motion-guide CPU nafnet_fp16.onnx aligned.png guide
.\PortraitMoments.exe --motion-views CPU nafnet_fp16.onnx gfpgan-v1.4-fp32.onnx aligned.png results
```

两条命令均为 Windows 离线研究入口，支持 `CPU` 或 `GPU`，可追加多组对齐的 512×512 人像和新输出目录。准备 [NAFNet-GoPro-width32 的 OpenVINO 适配模型](https://huggingface.co/mlboydaisuke/NAFNet-GoPro-width32-OpenVINO/tree/559d731252571b5c636dc00d7f0034caaf37669e) 中的 `nafnet_fp16.onnx`，SHA-256 为 `9e3e1699ffddf39a17a9572ef7da7030da6b96827f681b60e59c041a5523d6e3`，输入输出均为 float32 RGB 1×3×256×256。生成命令还需要现有 GFPGAN 1.4 模型。程序仅加载本地文件。

- `--motion-guide` 估计面部三个尺度的梯度方向，沿变化较弱的轴压缩，用单次 NAFNet 预测修正量。只将修正量映回原图，保留原始坐标。此命令输出一张诊断图，不做候选筛选。
- `--motion-views` 用两个压缩尺度的修正结果引导 GFPGAN，将生成的亮度细节按局部对比度映回脸部。先检查融合图（51），再检查方向去拖影图（52）。每张都要通过回放、局部相关和细节检查。第二张还要通过双向差异检查，至少两处五官的局部残差达到 0.10。若均未通过，不创建该图的输出目录。
- 每组输出记录为组号、`views`、数量，随后每张图依次记录分支号、模糊回放相关、四区平均相关、带通细节标准差。分数不能换算为外观真实概率。每组独立处理，输入图不会相互影响。

适合测试单向拖影假设。明显的镜框、屏幕条纹或眼睑本身也可能影响主轴估计。生成可能改动眼睛开合、眼镜形状和表情。请结合原输入逐张核对。

## 分开处理阴影与反光的单图候选

```powershell
.\PortraitMoments.exe --reflectance-views CPU gfpgan-v1.4-fp32.onnx aligned.png results
```

Windows 本地研究命令，使用与 `--motion-views` 相同的 GFPGAN 1.4 模型。只读取本机文件，可选择 CPU 或 GPU，并可追加多组对齐的 512×512 BGR 人像和输出目录。每组单独推理。无需运动模型或训练样本库。

- 分支 61 在对数亮度中部分分离阴影。强烈偏红时利用色差给出的额外对比。
- 分支 62 检查眼部亮点可能由反光造成的假设，减弱这部分信号。强烈偏红的暗图使用局部中位数估计明暗场。两种假设都通过生成模型产生细节，并按输入的局部对比度融合。输出图会校正过暗或过亮的照明。
- 模糊回放相关至少 0.90，四区平均相关至少 0.85，最弱区域至少 0.75，局部带通细节标准差在 0.85 到 7.50 之间。按 61、62 的顺序筛选。已入选一张时，另一张还要通过双向差异检查，至少两个五官区域的配准残差达到 0.10。
- 每组记录组号、`views`、入选数量，然后按文件顺序列出每张图的分支号、回放相关、四区平均相关和细节标准差。没有通过的图时不创建输出目录。输出目录已存在会报错。

图中的眼睑、眼镜和牙齿可能是模型假设。相关值和细节标准差无法换算成真实外观的概率。

## 方向回放与候选补选

```powershell
.\PortraitMoments.exe --directional-views CPU gfpgan-v1.4-fp32.onnx aligned.png results
.\PortraitMoments.exe --directional-score aligned.png proposal.png
```

- `--directional-views` 沿用上节的参数、输出格式和两份生成稿。先保留原有 61、62，再对未入选的稿件尝试方向拟合（71、72）。每份生成稿最多选一次。仍需通过双向局部差异检查。
- 在缩小的人脸上估计直线运动的方向和长度，再对亮度残差做四次反投影。生成时模糊核居中，回放时独立重估模糊核并搜索平移。四区相关和整体相关都用回放图计算，细节仍在清晰稿上计算，阈值同上。该假设不能模拟复杂曲线或不同五官的独立运动。
- `--directional-score` 单独检查一对对齐图，可追加更多输入和候选对。每行依次输出是否通过（1 或 0）、回放相关、四区平均相关、清晰稿的细节标准差。只检查单张的模糊一致性和细节，不做候选间去重。该命令不加载生成模型。
- 单张模糊图的回放吻合不能验证清晰人像的真实外观。本实验不会修改默认应用流程。

## 运动分量与眼睑轮廓

```powershell
.\PortraitMoments.exe --component-views CPU exposure.onnx gfpgan-v1.4-fp32.onnx aligned.png results
```

- 单张 512×512 对齐 BGR 人像。允许改用 GPU 或在末尾追加成对的输入和新输出目录。沿用 `--reflectance-views` 的命名和分数顺序，另外报告曝光模型、编码器和解码器的实际设备。只读取本地输入和模型。曝光模型采用第 665 轮的四路亮度预测图。
- 先保留明暗与反光假设 61、62。对强烈偏红暗图和过亮输入停止补选，避免重新引入偏色。对其他图用面部梯度估计运动方向，沿该方向压缩得更多。每个尺度运行四次变换推理，统一相对时间方向后预测中段和端点差，展开时还原局部对比度。单张图无法确定真实运动顺序。
- 分支 81 用压缩较大的结果估计曝光期间的一种外观。82 在另一个尺度上增强局部暗线，引导 GFPGAN，估计两眼暗线的纵向位置和宽度，限制眼睑高度，并根据局部相关性融合细节。细节处理可能使镜框弯折或产生额外纹理。
- 两路只选一个。均须通过 61、62 的单张检查，82 还要求回放相关至少 0.96。当 81 合格时，82 的细节标准差要高出 10% 才采用。选出的图须达到 1.6，并与每张已有图都通过双向差异检查才能追加。如果只有一张原候选且差异不足，仅在运动候选的回放相关至少 0.97、比原候选高出至少 0.015 且细节不低于原候选一半时用它替换原候选。替换后可能牺牲锐度。细节分对噪声也敏感，补选图可能仍有拖影。结果供研究对照，不能从分数推断身份或真实外观的概率。

## 两种尺度的曝光外观

```powershell
.\PortraitMoments.exe --exposure-states CPU exposure.onnx aligned.png results
```

- 研究命令。CPU 可换成 GPU。每组使用一张 512×512 对齐人像和一个新的输出目录，可以追加多组。仅使用第 665 轮的本地曝光模型，每组至多四张 `candidate-N.png`。编号表示保留顺序，不表示时间或概率。
- 先对 `--exposure-curved` 的输出按顺序去重。新增图也要和已选的每一张进行双向检查。局部对齐后，眼、鼻、口四区至少两处的差异达到 0.10 才保留。
- 从同一输入估计常规运动和沿运动轴压缩后估计的运动。统一方向并局部调节幅度，分别尝试两者加权和、去除部分共同运动的残差、压缩尺度自身。每种尝试先检查一对端点以及位于三分之一幅度处的两张内帧，再逐张检查局部特征和差异。通过整组检查不要求最终保留全部四张。
- 无法推断真实运动的时间方向。对模糊输入可能仅输出一张仍有拖影的图，反光和重影也可能误通过差异检查。没有清晰参照时无法据此确认真实外观。

## 共享人脸风格的清晰候选

```powershell
.\PortraitMoments.exe --trajectory-views CPU exposure.onnx gfpgan-v1.4-fp32.onnx aligned.png results
```

- 研究命令。支持 CPU 或 GPU，可追加成对的输入与新目录。每组只输入一张 512×512 对齐人脸。使用本地曝光模型和 GFPGAN 1.4，无需联网。日志分别报告曝光、编码和解码的计算设备，配准及筛选在 CPU。
- 沿用 `--exposure-states` 的运动候选。只有一张、整体偏红暗或过亮时，改用原图的两种光照假设。编码后共享部分风格参数，各自保留空间条件。每张生成图用自己的运动估计配准，低频位置修正部分共享，再分尺度校正与输入不一致的轮廓。
- 仅保留通过回放、局部结构和细节检查的结果，每张都与已保留图做双向差异检查。至多四张，无合格图时返回零且不创建输出目录。日志中 91 至 94 表示生成顺序，另列回放相关、区域支持度、细节标准差。模型可能误画眼睑、牙齿或镜框，分数不能解释为真实外观概率。
- 对未入选的生成图，在原图低频亮度上加入部分运动变化及对应的生成细节，依次尝试 6、3.5、2.3 像素尺度。每个分支只取第一个通过单图检查的版本，仍需通过与已选结果的差异检查。保留先前已选图及顺序。补选可能把原图重影带回人脸。

## 三路组合

```powershell
.\PortraitMoments.exe --combined-views CPU exposure.onnx gfpgan-v1.4-fp32.onnx aligned.png results
```

- 研究命令沿用 `--trajectory-views` 的本地模型、设备、单图输入和多组调用约定。所有运动估计与生成图只由当前输入产生。低频曝光状态和共享风格渲染结果各算一次。
- 为每张运动估计选同序号的生成稿。缺少同序号时，按再模糊后的中频相关值选最接近的生成稿。以 Farnebäck 光流配准，平滑后位移上限 10 像素。局部频带相关性、梯度夹角和能量比控制细节转移，生成全脸局部融合与眼部优先两种图。偏红暗及过亮图只走原光照解释。
- 先尝试全脸融合（101 至 104），再选共享风格（91 至 94），最后补入眼部优先（111 至 114）。每张须通过单图回放及局部检查，细节标准差 1.60 至 7.50。每对均需通过双向差异检查，局部对齐后至少两处残差达到 0.10，最多四张。检查未通过时可能没有输出。编号表示来源，分数无法证明人物真实外观。
- `--combined-recall` 用相同参数启用补选。普通曝光下额外检查较强压缩尺度的一端及另一尺度的眼睑估计，按 `--component-views` 的条件选出一个，再检查第一尺度的反向端点。81、82、83 分别代表上述三种来源。能通过单图检查且不同于全部在选图时追加，仍以四张为限。若只与一张重复，须回放至少 0.97 且提高至少 0.015，区域平均至少 0.95 且更高，细节至少保留 55% 才会替换。与多张相似则不替换。补选可能牺牲局部清晰度，不能保证更像原片。

## 局部细节预测

```powershell
.\PortraitMoments.exe --profile-views CPU exposure.onnx gfpgan-v1.4-fp32.onnx aligned.png results
```

- 使用 `--combined-views` 相同的输入、设备和分数格式。两份本地模型执行后，用 CPU 计算单图局部回归。每个像素按梯度方向、方向一致性和频带能量比选择滤波器，对称采样三个尺度的邻域，同时预测配准与未配准短曝光的亮度差量。系数由 70 组训练视频帧拟合，已编译进工具，运行时无需配对数据。
- 新分支 121 通过同一套单图回放、局部和细节门槛后，保留与它不同的三路组合候选。如果筛选会减少候选总数，则沿用原组。红色偏暗或过亮时沿用原组。最多四张，也可能没有合格候选。不可将分数解释为概率。该研究命令不改变正式应用默认路径。
- 如果局部预测要替换外观近似的图，要求保留原细节分数的至少 75%，且不低于原分数和 2.0 中较小的值。原组已有四种不同外观时，不会为加入第五种外观淘汰其中任何一张。带通分数也受噪声影响，无法确保主观清晰度。

## 单图曝光预测和反光实验

```powershell
.\PortraitMoments.exe --phase-views CPU exposure.onnx phase.onnx aligned.png results
.\PortraitMoments.exe --phase-reflected CPU exposure.onnx phase.onnx gfpgan-v1.4-fp32.onnx aligned.png results
```

输入为单张已对齐的 512 × 512 BGR8 人像。可把 CPU 换成 GPU。每次应使用新的输出目录。两条命令都从同一张图估计四个曝光时刻，按时间正序和反序各预测一次，合并结果。曝光模型与修正模型分别见本机第 665、780 轮记录。推理依赖本地 OpenVINO 和 OpenCV，运行时不需要训练数据或 Python。

- `--phase-views` 选择通过单帧或联合曝光验证的外观，最多四张。日志的 joint 为 1 时 agreement 衡量整段预测的平均曝光，为 0 时衡量单张回放。detail 是局部高频强度，可能受噪声影响。
- `--phase-reflected` 从两个端点估计受反光或暗部干扰的区域。只在眼部左右受干扰程度有差异时借用对侧的部分对比度。将修正后的引导图水平翻转，生成后翻回原方向，再按原始像素复核。没有候选通过时输出为空。保留两张时要求局部纹理及五官整体形状都存在差异。两张的形状过于接近时保留单帧回放相关度更高的一张。
- 反光分支容易推测出不存在的镜框、眼角和口部细节。分数不表示真实概率。这是用于对照的研究命令，不改变桌面版默认处理方式。

### 检查四个时刻的筛选过程

`PortraitMoments.exe --phase-audit CPU exposure.onnx phase.onnx aligned.png output` 接受与 `--phase-views` 相同的参数，也可指定 GPU。输出目录按时刻存放四张诊断图，包含被排除的图像。日志中 `audit` 从 0 开始，`eligible=1` 表示通过基础检查，`rank=0` 表示未选入，正数表示在普通模式中的输出顺序。只有选入的图才会另记一行 `phase`。分析去重和排序时请使用独立目录，避免把诊断图当成最终候选。

### 用第二个预测器补充漏掉的外观

`PortraitMoments.exe --phase-pair CPU exposure.onnx spread.onnx alternate.onnx aligned.png output` 支持 CPU 或 GPU，后面可以继续追加输入和输出目录对。两个修正模型都接收同一张 512 × 512 对齐人像和相同的四个运动估计。程序先保留第一组结果，第二组独立校验曝光，剔除与第一组重复的外观后再选取彼此有差异的子集。合计最多四张。日志中 `branch=0` 表示第一组，`branch=1` 表示新增候选。时刻编号仅在各组内有意义。清晰度和回放相关度都不能用作身份置信度。第 784 轮研究记录给出了权重复现方法。

### 从同一张图尝试多条运动轨迹

```powershell
PortraitMoments.exe --phase-axes CPU exposure.onnx spread.onnx alternate.onnx aligned.png output
PortraitMoments.exe --phase-axes-net CPU exposure.onnx spread.onnx alternate.onnx oriented.onnx aligned.png output-net
```

两条命令均支持 GPU。前两组保留 `--phase-pair` 的结果。新增分支用眼、鼻、口的多尺度梯度选一个轴向，再试垂直方向和两条对角线。每个方向从原图预测四个短曝光时刻，第二条命令还用专门的修正网络处理这些预测。分支分别验证曝光，跨方向去重。合计最多八张，既有结果排在前面。

日志中 `branch` 为 2 到 9 时，运动方向按 `(branch - 2) × 22.5°` 计算，图像右方为零，顺时针增加。轴向没有先后之分。研究工具可能把重影算作外观变化，入选图仍需人工核对。第 785 轮文档记录了参数拟合和模型训练方法。

### 复用同一组预测检查非匀速运动

```powershell
PortraitMoments.exe --phase-recall CPU exposure.onnx spread.onnx alternate.onnx aligned.png output
```

可指定 GPU。该研究模式使用与 `--phase-pair` 相同的两组预测，保留已有结果并按原序输出。分支 2、3 分别从分支 0、1 的四个预测时刻中补选，最多共八张。没有额外参考图输入。图像细节门槛保持 1.6 到 7.5。

原联合回放失败时，按 1、2、2、1 的权重合成曝光，对合成图只允许一次全局平移。每个时刻分别匹配整体位置，再核对眼、鼻、口的局部纹理，不强制沿直线运动。补选时要求原有的双尺度外观差异，且至少两个区域的局部对齐残差达到 0.04。另检查能否用原位叠加平移、对称平移叠加来解释差异，能解释的跳过。该检查只覆盖有限范围的等权重影。

`agreement` 是回放相关指标，`detail` 是局部频带强度。残余拖影和噪点也可能得高分，不能据此推断身份、概率或确认人眼可见的外观变化。详见第 786 轮复测。

### 双网络全局选图

```powershell
PortraitMoments.exe --phase-cover CPU exposure.onnx spread.onnx alternate.onnx aligned.png output
```

可指定 GPU。该实验模式用两个预测器各生成四个时刻，分别按原来的单帧或匀速回放和细节条件检查。把两个网络通过检查的时刻放在一起，枚举所有组合。每对输出都要通过 `differentShutterViews`，包括至少两个区域的局部对齐残差达到 0.10。先选张数最多的组合，再选择其余预测到最近入选图的总距离最小的一组。距离在眼、鼻、口四个区域分别计算两个频段的相关性损失，允许小范围平移。输出保持原像素，按网络和时刻排列。两个网络之间没有主次筛选顺序。

用 `--phase-audit` 分别运行两个网络可导出全部中间结果。研究评分函数 `selection_bound` 允许使用参考帧事后检查，分别求固定候选在任意合法组合及最大张数组合下可达的匹配数。只有评测脚本接触参考图。时间上的位移、重影或噪声仍可能被误认为不同外观，相关度也不能解释为身份概率。

### 无时间顺序的四种外观预测

```powershell
PortraitMoments.exe --phase-modes CPU exposure.onnx spread.onnx alternate.onnx modes.onnx aligned.png output
PortraitMoments.exe --phase-modes-audit CPU exposure.onnx spread.onnx alternate.onnx modes.onnx aligned.png audit
```

两条研究命令均支持 GPU。输入为单张对齐的 512 像素 BGR 人像。先按 `--phase-pair` 选出最多四张，再用额外的 ONNX 网络接收模糊原图和第二个时序模型的四个浮点亮度预测。它学习四个不固定顺序的局部变化。每个新增候选单独核验回放和结构，排除与旧结果或同批结果重复的外观。最多共八张，不替换旧结果。

普通命令只保存选中图。审计命令固定导出十二张内部预测，1 到 4、5 到 8 为两个网络的时间预测，9 到 12 为外观预测，含未通过检查的图片。日志中 `branch=2` 的 `phase` 仅为从零开始的输出编号，`audit` 逐个报告这些预测排除旧图重复后的资格和组内入选次序。只能用单图回放检查这四张，不能把它们当作一个运动过程，也不能把回放相关度解释为真实概率。训练和评分复现见第 788 轮记录。

### 局部重影排序

```powershell
PortraitMoments.exe --phase-clean CPU exposure.onnx spread.onnx alternate.onnx modes.onnx judge.onnx aligned.png output
PortraitMoments.exe --phase-clean-audit CPU exposure.onnx spread.onnx alternate.onnx modes.onnx judge.onnx aligned.png audit
```

这两条研究命令支持 CPU 和 GPU。四块 64 × 64 的高通亮度用于比较左右眼、鼻、口的重影。只在原十二张预测内换图，替换图须独立通过回放，仅与一张原候选重叠，且与所有其余入选图均有明显差异。至少三个局部分数上升，把每处增量截断至 ±2 后均值须高于 0.2，细节强度至少保留九成。按增量依次接受彼此兼容的替换。排序分仅反映学习到的局部偏好，不能辨认身份。审计命令额外导出所有十二张原始预测，`patch` 记录各区域排序分，`initial` 是替换前无序分支的资格，`branch` 行记录最终保留图。

把 `--phase-clean` 换成 `--phase-guarded` 可以测试回放保护。完成换图后，如果旧图依赖整段运动回放，或者新图独立回放相关度低于旧图，恢复该位置的旧图。这个规则只能保护可测量的回放一致性，仍可能漏掉实拍外观。两种选择均为独立的实验命令。训练、评分和复现见第 789 轮报告。

### 用模糊输入与候选的成对局部比较外观

```powershell
PortraitMoments.exe --phase-bank CPU exposure.onnx spread.onnx alternate.onnx modes.onnx aligned.png predictions
PortraitMoments.exe --phase-ranked CPU exposure.onnx spread.onnx alternate.onnx modes.onnx judge.onnx aligned.png output
PortraitMoments.exe --phase-ranked-audit CPU exposure.onnx spread.onnx alternate.onnx modes.onnx judge.onnx aligned.png audit
```

三条研究命令均支持 CPU 和 GPU。第一条仅导出单张输入的十二张原始预测供构造训练对，跳过选择和回放。后两条使用第 790 轮双通道评分器。每块输入为候选及其对应观测的高通亮度，批次顺序为左图眼区、右图眼区、鼻、口，形状为 4 × 2 × 64 × 64。推理不接收实拍参考。排序分用于同输入下的相对比较，不能作为身份概率。

替换沿用局部重影实验的差异、细节和排序增量规则。常规模式只写选中图，审计模式额外保留全部预测，日志格式与 `--phase-clean-audit` 相同。旧单通道评分器只能用于原有命令，模型不可混用。

### 用观测和初选图共同预测细节修正量

```powershell
PortraitMoments.exe --phase-polish CPU exposure.onnx spread.onnx alternate.onnx modes.onnx judge.onnx detail.onnx aligned.png output
PortraitMoments.exe --phase-polish-audit CPU exposure.onnx spread.onnx alternate.onnx modes.onnx judge.onnx detail.onnx aligned.png audit
```

两条命令都可将 CPU 换为 GPU。第 791 轮的研究模型以原输入和单张初选图为两个通道，分别减去 σ 为 9 的高斯低频并除以 24，输入 1 × 2 × 512 × 512，输出 1 × 1 × 512 × 512 的修正后亮度高频。按原比例计算与初选图的亮度差，截断在 ±22 内，以椭圆窗口叠加到原色图。

每次修正后单独核对模糊回放、细节强度和与其余图的差异。未通过则保留原图。再尝试从未使用的无序预测里补充通过检查的图，合计最多八张。常规模式仅输出最终选中图。审计模式按顺序保存 N 张初选、N 张修正试验和 K 张最终图。N 与 K 见日志 initial 和 final。各分数只描述观测支持和局部细节，无法证明身份。

### 用不同眼睑和唇线引导清晰候选

```powershell
PortraitMoments.exe --expression-views CPU gfpgan-v1.4-fp32.onnx aligned.png output
PortraitMoments.exe --expression-audit CPU gfpgan-v1.4-fp32.onnx aligned.png audit
```

两条命令都可将 CPU 换成 GPU。每次输入一张 512 × 512 的对齐人像。先调整曝光，从两个尺度的暗线估计眼、口中心。引导 0 保留观测，1 模拟较开的眼睛及露齿，2 模拟较窄的眼睛和收拢的嘴唇。引导只传入生成器。对解码后的图，按原图检查单帧模糊回放、四个五官区域和细节强度。多张输出须两两通过双向比较及局部残差检查。

常规命令只保存通过检查的候选。审计模式的前六张依次为三个分支的引导和未经筛选的生成图，然后才是通过筛选的候选。日志中每个候选四项依次为分支编号、回放相关、四区平均相关、细节强度。生成的眼睛、牙齿、眼镜等细节均为假设，分数不能表示身份概率。

先核对生成原稿，原稿通过则直接采用。原稿未通过时依次按 1、0.66、0.38、0.20 的权重混合中频亮度，保留首个满足检查的结果。引导 2 另尝试减弱眼周孤立强反光。两眼都在深阴影中时先考虑有明确眼睑的分支。审计模式前三对始终按引导编号 0、1、2 排列，最终图的顺序以日志为准。

### 用测得的姿态约束生成，保留运动预测

```powershell
PortraitMoments.exe --phase-anchored CPU exposure.onnx spread.onnx alternate.onnx modes.onnx judge.onnx detail.onnx gfpgan-v1.4-fp32.onnx hr-nosa-wflw-geometry.onnx aligned.png output
```

可将 CPU 换成 GPU，每组使用单张 512 × 512 对齐输入。前六个模型与 `--phase-polish` 相同，原有选择保持顺序与像素。再由 HR-noSA 在两个裁剪尺度分别估计五官位置、间距和偏转。测量不一致、过度侧转或五官尺寸异常时，仅允许不加眼口引导的生成分支。其他情况根据双眼、嘴的实测位置和各自朝向绘制两种引导。引导只输入 GFPGAN。未测得人像是否戴眼镜，仍可能误生成镜框。

先把生成结果的中高频亮度按观测对比度投回原图。眼周阴影很深时优先试用重新照明的原稿。只保留独立通过模糊回放、细节和逐对差异检查的补充图，包括原有预测在内至多八张。日志中的分支 3 为补图，phase 0、1、2 分别为无额外引导、开眼露齿引导和窄眼收唇引导，编号不表示概率或真实表情。pose 为 1 表示允许添加引导，eligible 逐位标明回放和细节是否合格，尚未排重。

`--phase-anchored-audit` 先写入每个允许分支的引导和生成原稿，按 0、1、2 排列，随后才写入与常规命令相同的最终输出。pose 为 0 时前两张为审计图，pose 为 1 时前六张为审计图。

### 由预测的曝光端点引导清晰假设

```powershell
PortraitMoments.exe --phase-conditioned CPU exposure.onnx observe.onnx gfpgan-v1.4-fp32.onnx aligned.png output
```

输入为一张对齐的 512 × 512 人像。CPU 和 GPU 都使用本地模型。先以曝光网络和四时刻网络按正反序预测，随后仅取两个端点的中频亮度变化引导生成。端点是内部估计，可能有重影，不能作为参考照片。保留一条只做曝光调整的原图引导。三条路径都不绘制眼口轮廓。眼周存在成片的强亮斑时，仅末端点引导减弱局部反光和重影。该操作也可能压低真实高光。原始输入和回放依据不变。

每个生成结果独立检查模糊回放和细节，未通过的图不参与选择。除双向差异检查外，至少两个对齐后的五官区域残差达到 0.18 才能同时保留。选择互相有区别的最大候选集合，数量相同时比较最低分再比较总分。排序分为回放相关加上 0.025 倍的细节强度，细节项以 4 为上限。可能输出零至三张。phase 0、1、2 分别对应无端点引导、首端点和末端点，均为推测，不能据此确认身份。

`--phase-conditioned-audit` 会先保存三对引导图与生成原稿，之后才是入选结果。用 `--phase-views CPU exposure.onnx observe.onnx aligned.png output` 可以单独检查四时刻网络筛选过的运动预测。SFace 中间特征仅用于训练四时刻网络，运行时无需加载 SFace。

### 联合筛选曝光端点和表情

```powershell
PortraitMoments.exe --phase-gallery CPU exposure.onnx observe.onnx gfpgan-v1.4-fp32.onnx hr-nosa-wflw-geometry.onnx aligned.png output
```

沿用 `--phase-conditioned` 三条路径。HR-noSA 在原输入的两个裁剪尺度上均通过姿态检查时，再引入两条带眼口轮廓的引导。phase 3 表示较开眼睑和露齿，4 表示窄眼和收唇。这两条是人为构造的表情假设，实际解码的表情可能与引导不同。所有结果均须通过单图匹配和清晰度检查。统一选择两两存在局部差异的集合。只保留确有区别的结果，可能为空。不得把任一结果用作确认身份的证据。

审计模式 `--phase-gallery-audit` 按编号顺序在最终图片之前写入每路的引导及原稿。总文件数减去日志里已选结果的数量，即为中间图片数量，姿态通过时为 10，其余为 6。运行时仅用本地文件，可将 CPU 换成 GPU。

### 从单张输入学习轮廓修正

```powershell
PortraitMoments.exe --phase-focus CPU exposure.onnx spread.onnx alternate.onnx modes.onnx judge.onnx detail.onnx aligned.png output
```

沿用 `--phase-polish` 的模型和入选位置。对当前输入自己增加两档模糊，学习四个方向上两种尺度的曲率能补回多少亮度。每组四时刻减去按 1、2、2、1 加权的修正均值。这样在像素裁剪和量化前，不额外改变这组预测的积分亮度。原本通过单张检查的图保持不变。只有凭整段运动通过的旧图允许替换，要求细节提高至少 0.06，继续依赖整段时吻合度最多降低 0.01。另试尚未入选的时刻，最多保留八张。每次改动都重新检查回放和与其余入选图的差异。

`--phase-focus-audit` 在正式候选前写出两个分支各四个修正时刻，方便复核整段。日志的 branch 0、1 表示两组有顺序的时刻，2 表示无序外观。joint=1 的分数只代表该分支整段的回放吻合度，不能作为单张图的正确概率。该入口是研究用途，可能放大重影。模型及图像只从本地加载，设备可换成 GPU。

### 保留原始引导并补充光照假设

```powershell
PortraitMoments.exe --phase-optics CPU exposure.onnx spread.onnx gfpgan-v1.4-fp32.onnx hr-nosa-wflw-geometry.onnx aligned.png output
```

使用与 `--phase-gallery` 相同的输入和模型接口。本次测试用已保留的 spread 权重。对眼周突出的紧凑亮斑，以外圈像素估计遮挡区域的亮度及颜色。若眼周同时出现深阴影和较亮像素，则试用最亮通道与灰度的混合、平方根曲线和减弱偏色。上述假设只影响部分生成引导，原始观测保留作姿态估计和回放检查。分支 0、1 不变，触发调整时 2 使用调整后的中性引导，3、4 使用调整后的表情引导。未触发时与同权重的 `--phase-gallery` 一致。

`--phase-optics-audit` 依次写出各路引导及原稿，再写入正式候选。姿态不可靠时不使用 3、4。亮斑可能是眼镜的一部分，补色可能删除真实边缘，生成图也可能补出不存在的细节。该实验不能推断身份或给出真实长相的概率。

### Joint exposure detail check

Use `--phase-sequence DEVICE exposure.onnx spread.onnx alternate.onnx modes.onnx judge.onnx detail.onnx INPUT OUTPUT_DIR [...]` for the experimental variant of `--phase-polish`. It applies the learned detail correction to ordered views, checks the resulting four-view exposure against the input again and rolls back a failed trajectory. Individually supported selections stay fixed. The audit form `--phase-sequence-audit` emits the original polish selections (count from `detail ... final=`), eight effective ordered views, then the new selections. Only the last block counts toward coverage. Agreement measures compatibility with the input. It cannot establish who was photographed.

### 对局部运动作出不同预测

```powershell
PortraitMoments.exe --phase-local CPU exposure.onnx spread.onnx alternate.onnx modes.onnx judge.onnx detail.onnx transport.onnx aligned.png output
```

设备可选 CPU 或 GPU。用单张对齐的 512 × 512 BGR 照片，先按 `--phase-sequence` 选择保留项，再用局部滤波模型分别预测四个曝光时刻。对无法按单帧检验的预测，先验证整段回放，若原检查失败，再检查合成曝光的位置、两种尺度上的五官局部吻合，以及相邻时刻位移的连贯性。分支 3 为新结果，与所有已保留候选逐对检查差异。合计至多八张。joint=1 只表示合成的曝光通过整段检查。清晰度和回放吻合度均不能用作原貌概率。

`--phase-local-audit` 在正式输出前附加四张未经筛选的预测以供检查。这四张图可能含重影和重复。入口仅供研究。

使用 `--phase-central` 可单独测试单候选替换。参数与 `--phase-local` 一致。仅当最后只有一个独立通过静态检查的候选时，比较两个内部时刻。替代项必须独立合格，细节值至少 1.60 且不低于原项的 85%，模糊回放相关比原项提高超过 0.0001。满足条件时保留相关较高的一张。多候选与依赖整段检查的单候选保持原样。回放相关提高不保证短曝光匹配提高。

### 单候选折中与反光假设

--phase-balanced 使用 --phase-central 的七个模型和相同的输入顺序。仅在留下单个独立候选且存在合格的中间时刻替代图时尝试等权合成。对合成像素再运行原图结构检查，要求回放相关不降，细节至少 1.60 且不低于原候选的 90%，失败时保留原候选。分支 3 的时刻编号表示参与合成的预测。--phase-balanced-audit 先写四张局部预测，恰有一个候选时再写一张原选择，最后写与日志一致的正式结果。前面的诊断图不参与计数。

--phase-optics 在眼区有小面积强反光且两次关键点定位一致时，沿双眼连线平滑眼周明暗，再构建两个表情引导。其余引导不变。平滑结果仅供生成使用，仍对未经平滑的输入检查回放。此假设可能消除真实镜框，也可能留下虚假镜框。清晰度和回放相关都不能证明原人的长相。

### 运动预测与生成稿融合实验

--phase-fusion 和 --phase-fusion-audit 采用与 --phase-optics 相同的输入。对齐每个 GFPGAN 稿件与同一观测的预测时刻，分三层估算局部投影，限制与原有边缘方向冲突的细节。每份稿件只有在融合结果单独回放通过、细节至少 1.8 且达到原流程同分支的 65% 时才会替换。最后按原流程重新去重。编号 0 至 4 沿用原流程，5 至 9 表示对应编号加 5 后的融合分支。此规则可能减弱眼部纹理或减少不同的表情，仍需核查人眼观感。

审计时先写四张预测，随后按分支依次写引导、生成稿和未筛选融合图，再写 control 日志对应的原流程入选图，最后写 phase 日志对应的本次入选图。原流程对照共用完全相同的推理结果。未启用该模式时沿用原行为。

### 局部纹理保留实验

--phase-resolved 与 --phase-fusion 共用模型及输入参数。保留原 --phase-optics 选出的整组结果供比较，再把各稿件最细尺度的纹理加到同分支的融合结果。分别在左眼、右眼和嘴部检查两次高斯平滑之差的能量，要求每区的二范数不低于每张原候选的 84%，整脸细节不低于原候选的 82%，并重新检查模糊回放。眼部极暗且原流程有结果时直接保留，避免引入剪切色彩。其余样本用相同差异门槛重选最多八张。资格通过和清晰度都不能保证眼神或身份一致。编号 0 至 4 为原稿，5 至 9 为新增纹理的分支。

### 局部补偿

--phase-adaptive 采用与 --phase-resolved 相同的输入、编号和选择规则。分别对眼睛和嘴部估计融合图相对原流程清晰候选缺少的高频能量。求解补充同一生成稿最细频带所需的非负系数，目标为该区原候选中最大二范数的 93%。系数截到 1.05，区域边缘做平滑过渡，单通道改变量限制到 32。未缺失的区域无需补偿。量化后重新应用局部纹理、清晰度和回放检查。细节能量与五官形状是不同的评测维度。

`--phase-sampled` and `--phase-sampled-audit` take the same arguments as
`--phase-optics`. Test two mirrored alignment conditions. When eye and mouth
geometry remains reliable after projection, also exchange lower-face spatial
conditioning between the two encoder pyramids. Each result is decoded as
one face and checked on the original exposure. Audit emits four motion
estimates, two encoder inputs, and each decoded draft (followed by its
texture variant on ordinary exposures) before the selected results.
Spatial combinations are hypotheses, not probabilities or recovered identities.

`--phase-explore` uses the sampled arguments. It replaces reflected margins
outside the projected crop with a feathered observation, checks the corrected
outputs, then tries the remaining motion assignments on ordinary exposures.
IDs 8–23 encode 8 + 4 × draft + motion slot. Additional results must satisfy
the same pairwise appearance test against every retained result. The sampled
audit mode keeps the original drafts and margins for reproducibility.

`--phase-render` and `--phase-render-audit` take the balanced arguments
followed by the GFPGAN and landmark models before the input/output pairs.
Each accepted motion estimate gets a separate decode. Use its local signal
to constrain new texture. Also consider full anchored drafts after the
motion renders. Recheck every output against the same raw image and earlier
outputs. In clipped light or when none survive, use spatial sampling with
the four local phases. IDs 0–7 are motion renders, 8–15 anchored alternatives,
and 16+ are the spatial fallback. Audit records the motion images first,
then each decoder draft and its corresponding render, then the selected set.

`--phase-project` uses the render arguments. Align each full decoder
estimate to its own motion phase. Fit observable luminance by back-projecting
the residual at two Gaussian scales, keeping a tether to the decoder prior.
Test these full portraits first (IDs 40–47), followed by any other render
that still passes the pairwise appearance checks. Neither the predicted
motion nor a strong replay correlation establishes the true appearance.

`--phase-paths-audit` is the render audit with twelve extra diagnostics
at the start. The three consecutive sets of four predictions are the
primary, alternate and local timelines from the same observation. The
unordered mode predictions are excluded from these timelines.

`--phase-integral` accepts the same arguments as `--phase-render`. It
retains the individual render candidates and tests each ordered four-frame
prediction against the common observation. IDs 48 through 59 have
`joint=1` and encode 48 + 4 * timeline + slot. Their agreement scores
describe the integration of the entire timeline. They do not measure
single-frame replay or the probability that a face is correct.

`--phase-structure` uses the same inputs as `--phase-integral`. It transfers
decoder texture in proportion to local contour agreement (IDs 24–31).
For a single high-contrast position it can instead select a sharper
projection (40). An endpoint that fails individual replay can only enter
via a verified four-frame exposure. For these joint IDs, subtract 64
and divide by 12 to recover the zero-based motion candidate. The remainder
is four times the timeline plus the replaced slot. The reported agreement
belongs to that reconstructed exposure. The output budget is the larger of
the motion and original render counts, capped at eight.

`--phase-photo` accepts the same inputs as `--phase-structure`. It estimates
illumination and chroma from each motion position, registers the decoded
face and limits the high-frequency energy to the estimated camera bandwidth.
Direct results use IDs 32–39. Joint results use the existing timeline
encoding. An individually supported view is considered before a displaced
endpoint. IDs 40–47 indicate relit expression candidates. If the relit set
fails replay or pairwise checks, the original expression set is retained.

`--phase-photo-detail` has the same arguments as `--phase-photo`. It
compares a directly supported view with the registered image before
bandwidth limitation. IDs 48–55 indicate at least 8% greater detail, no
loss in single-frame replay, replay at least 0.95 and separation from all
other results. Joint positions are left intact and start at ID 64.

`--phase-consensus` takes the same inputs as `--phase-photo`. For each motion
position it selects the nearest translated view in each of the three
predicted trajectories. Local band agreement controls residual averaging
and the transfer of registered decoder detail. The three trajectories are
correlated estimates from the same single exposure. Their agreement cannot
be interpreted as an independent measurement or a probability of identity.
The photographic IDs, replay and diversity gates still apply. The shadow
and glare fallback does not have paired motion drafts and is unchanged.

`--phase-appearances` extends `--phase-consensus` without changing its
initial outputs. If there are no paired decoder drafts, keep the relit
expressions unchanged. On accepted four-position paths it transfers locally
supported detail from those outputs and redistributes the luminance
correction in three directions orthogonal to the [1,2,2,1] exposure.
Bounds are imposed before editing so quantization and saturation preserve
the predicted exposure exactly in each color channel. The predicted
exposure itself is an approximation to the measured image.

IDs 160–171 are additional joint results. Subtract 160 and divide by
four for the timeline, with the remainder giving its slot. All four
edited views must pass the joint test. In addition to the original
shutter difference test, require local changes after registration in
at least two regions and a broad change in shape in both directions.
Scores are diagnostics for a path, not probabilities of a person's
appearance.

`--phase-reproject` optionally replaces an added exposure hypothesis with
a clearer one at the same position. A decoder draft is registered to
that position. Its local detail is redistributed among the four frames
to preserve the predicted exposure. Each replacement has its own
trajectory, with ID 172–183 (subtract 172 before decoding). Require over
8% additional detail, whole-path compatibility and distinctness from
every other current output. The two variants are never both shown.

### Long motion and the representative image

`--phase-travel` takes the same arguments as `--phase-appearances`.
It keeps that candidate count. For an existing aligned decoder draft,
estimate the unsigned direction from six scales of normalized gradients.
The direction fit uses 56 paired bursts. The vector magnitude was a poor
estimate of displacement, so test a 38-pixel travel hypothesis in the
512-pixel face crop. This length and the thresholds were explored on
development data.

Estimate contrast after simulating exposure. Apply five residual
corrections to the moving latent, then check the full trajectory and
the two center positions separately. A replacement requires whole-path
agreement of at least 0.98, zero-shift contour correlation above 0.90,
detail in [1.60, 7.50] and at least 85% of the current detail. It must
represent the same appearance as the replaced output while remaining
distinct from every other candidate.

For a replacement subtract 196 from the reported ID. The quotient on
division by 12 is the draft index and the remainder is 9 or 10 for the
two interior positions of the longest trial. Agreement belongs to all
four positions together. Temporal reversal has no special meaning.
See round 807 of the paired evaluation for the failure cases.

### Eye-region highlights

Run `--phase-highlight` with the same arguments as `--phase-travel`.
This optional research path keeps the existing outputs and tests one
additional explanation of a compact highlight. For example, both a
reflection from the photographed screen and a reflection on eyewear
can be consistent with a few bright pixels. Neither can be established
from the generated image.

The alternate pass uses the unmasked observation, combines global and
local luminance normalization, and decodes one GFPGAN draft. It borrows
low-frequency illumination and chroma from the observation and adjusts
detail gain locally. The generator uses the existing CPU or GPU device
and requires no new weights. At the eight-view cap it skips the pass.

ID 60 represents the alternate. Its agreement is a single-frame
Gaussian replay score. Each eye, the nose and the mouth must reach
0.75 local correlation with the input, their mean must reach 0.85,
the replay must reach 0.90 and band-pass detail must be in [1.60, 7.50].
The candidate must also pass the bidirectional appearance test against
every retained result. Neither this score nor the generated accessories
provide evidence of identity. See round 809 for the limitations.

### Separate a compact reflection from the portrait

`--phase-layers` is a research mode with the arguments of `--phase-highlight`.
It tries a reflection-free estimate first (61), then tests the original
highlight (60) against the retained gallery. A kernel regression estimates
the smooth RGB observation inside the mask from an external ring. The mask
is fixed before synthesis. For 61 the printed agreement is replay against
the estimated observation. An additional check against the actual input
omits the mask from both sides of the normalized convolutions. Each visible
feature needs at least 65% support and correlation of at least 0.75. The
mean over both eyes, nose and mouth must reach 0.85. These checks cannot
verify the missing pixels. Glasses or their absence remain hypotheses.
Use the round 810 report for paired tests and the synthetic glare protocol.

### Single-view detail refinement

`--phase-visible` takes the same arguments as `--phase-layers`. If a
single phase 32 is left on an input without a detected eye reflection,
the normalized guide also gets a chance to supply **one replacement**.
The replacement must pass the standard photometric checks, improve
both detail and replay, and stay in the same appearance class under
the bidirectional feature comparison. A successful replacement is
reported as 62. A tie or a change in feature shape retains the original.
This does not measure a probability of likeness.

### Experimental exposure calibration and crop boundaries

`--phase-window` takes the same arguments as `--phase-visible`. It tries
one frequency correction for a leading 32 or 33. Phase 63 replaces that
view only if it preserves the appearance, keeps sufficient detail, passes
the structural checks and maintains replay agreement. The two 14 x 16
tables in aperture_transfer.inc come from the round 811 paired study.

This switch writes **four-channel PNGs**. Alpha marks the estimated
visible area. Reflected padding remains in the RGB channels for auditing.
Boundaries near the center are reported as uncertain and left unchanged.
The extra duplicate check uses identical pixels in hidden areas. If the
whole-face comparison is inconclusive, the views must still pass the
shutter and patch tests. Two supported features must also differ after
independent, reversible alignment of the eyes, nose and mouth. The
stronger of the two must reach 0.15 in both band and gradient residuals.
Flat regions and patches near inferred padding cannot supply this evidence.

For a leading 32 or 33 retained after the first calibration, two signed
filters have the same learned spectral magnitude and opposite phase.
They give alternative guides for transferring matched high frequencies.
At most one result (58 or 59) replaces the leader. It must improve
replay, keep at least 85% of the detail and the absolute detail floor,
and preserve the distinction from other views. This rule cannot validate
the true face or any unseen appearance. See the round 812 evaluation.

## 依据模糊回放补偿五官

实验命令 `PortraitMoments.exe --residual-views CPU gfpgan.onnx aligned.png output` 接受一张 512×512 BGR 对齐图和本地 GFPGAN 1.4 浮点模型。设备可以选 `GPU`。输出目录须不存在。与 `--feature-views` 使用相同的文件格式。每张图报告候选数，再逐项打印假设编号、回放相关性、局部支持度和高频细节强度。数值不代表原貌的概率。

- 编号 0 为中性灰度图。先保留解码结果的明暗，再逐级增加观测中可辨别的五官轮廓。每步检查眼鼻口局部支持、全脸回放和细节强度，采用第一个通过的强度。
- 编号 1 为可选的第二张灰度图。先将第一张草图按标准差 5 像素模糊，按两个频段的局部反差归一化回放误差，再把误差加回模型引导图，重新解码。叠加观测前，用两种模糊宽度比较眼鼻口。至少两处改善、总体改善且没有明显退步时，才在第一张图的同等观测强度下检查新候选。再检查可见区域、局部轮廓和整体差异。灰度或对比度变化本身不能增加候选。
- 编号 2 为原有的单次生成与曝光匹配结果。未加观测的灰度草图已经高度吻合时优先保留它对应的彩色版本。灰度匹配失败时也尝试此路径。均未通过则不输出候选。

该模式只用于研究。输出可能带有原图无法证实的眼镜、牙齿或其他细节。
