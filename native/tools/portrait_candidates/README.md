# 离线人脸候选筛选

本研究命令输入同一人脸的三张 512×512 对齐裁图，依次为原始观察、已生成的 CodeFormer 和 AMD PSFR-GAN 候选。它用 HR-noSA 的 98 个关键点测量形状变化，并将候选模糊、校正曝光后与原始观察比较。关键点推理及图像计算均使用 CPU 单线程。运行时只读取本地文件。

## 构建

使用 MSVC x64、Windows SDK、OpenCV 4.13.0 Windows world 包、ONNX Runtime 1.24.4 x64 CPU NuGet 包及 nlohmann/json 3.12.0 单头文件。构建参数与仓库主构建脚本采用相同目录结构。下例中的环境变量指向已展开的依赖根目录，`JSON_HEADERS` 内应有 `nlohmann/json.hpp`。

```powershell
$build = @{
    OutputDirectory = "$env:TEMP\portrait-candidates"
    MsvcDirectory = $env:MSVC_TOOLS
    WindowsSdkDirectory = $env:WINDOWS_SDK
    OpenCvDirectory = $env:OPENCV_BUILD
    OnnxRuntimeDirectory = $env:ORT_NUGET
    JsonIncludeDirectory = $env:JSON_HEADERS
}
.\build.ps1 @build
```

默认 SDK 版本为 10.0.26100.0，可用 `-WindowsSdkVersion` 指定。脚本将程序及 OpenCV、ORT DLL 放入输出目录。目标机可安装 x64 Visual C++ 运行库，也可用 `-CrtDirectory` 将现有 x64 运行库复制到程序旁。如果复用主应用的 DirectML 版 ORT 包，另传 `-DirectMlDirectory` 复制依赖 DLL，命令仍使用 CPU。

## 运行

准备 WFLW 版 HR-noSA ONNX 关键点模型。已验证导出的 SHA-256 为 `7c155d39f979ff29d8af4801f8bfe24e94c3b4c154628f5d9aa9a53346efda66`，输入为 `pixels`，输出为 `landmarks`，形状为 1×98×2。 此导出使用 ONNX opset 17，接收 1×3×256×256 的 BGR float32 张量（归一化到 [-1, 1]）。对应 WFLW 权重的 SHA-256 为 `066d150329f57bdba780ae8915a7ec7c158436c8affaba6dfcd98603cab84b1e`。[作者模型实现](https://github.com/ca-joe-yang/regression-without-softarg/tree/b391d21aae976fdeecbc22285aae8702faecd00e) · [作者 WFLW 权重](https://huggingface.co/Yeh-Purdue/regression-without-softarg/tree/5f47d639d868cf54afcc6226091a5178165e68be/WFLW)

```powershell
$exe = Join-Path $build.OutputDirectory 'PortraitCandidates.exe'
& $exe .\hr-nosa-wflw-geometry.onnx .\source.png .\codeformer.png .\amd.png .\outputs
& $exe --fit-duplicate .\hr-nosa-wflw-geometry.onnx .\source.png .\codeformer.png .\amd.png .\outputs
& $exe --texture-guard .\texture-guard-v1.json .\hr-nosa-wflw-geometry.onnx .\source.png .\codeformer.png .\amd.png .\outputs
```

标准输出每行是一个新结果目录的 UTF-8 绝对路径。批量处理可在同一命令后重复追加四个参数 `source codeformer amd output-directory`。同一批复用关键点模型会话。每个成功样本独立发布，重试会生成单独的结果目录。

## 生成不同嘴形的候选

`--mouth-variants` 对一张 512×512 对齐候选生成若干局部嘴形。开合量是内唇沿嘴角连线法向的跨度除以嘴角距离，参数范围为 `(0, 1]`。同值只处理一次。变形限制在口部，位移向嘴角和外缘平滑衰减。模型再对输出测量一次开合量。`selection.json` 记录请求值、重测值和 PNG 文件名。

```powershell
& $exe --mouth-variants .\hr-nosa-wflw-geometry.onnx .\candidate.png .\outputs 0.08 0.20
```

## 枚举两段曝光相容的短曝光画面

已知图像由同坐标的短、长两幅 RGB8 画面加权平均并半入取整时，可用一张观测图求出每个短曝光像素通道的精确上下界。权重为正整数，第三个数值参数限制长曝光画面与观测的逐通道最大差异。输出中的两幅边界图共同表示完整相容集合。实际照片的曝光比例和成像过程需要独立确定。

```powershell
$first = & $exe --short-exposure-cover .\source.png .\outputs 1 31 5 3 12
& $exe --short-exposure-cover .\source.png .\outputs 1 31 5 3 12 $first
& $exe --short-exposure-project .\source.png .\outputs 1 31 5 .\candidate-a.png .\candidate-b.png
```

枚举命令最后两个数依次为舍弃低位数和每页最多张数。舍弃 0 位时逐张枚举相容光栅。舍弃 `b` 位时，每个与相容集合相交的 RGB8 量化单元取一个确切相容的代表，代表与同单元内任一光栅的逐通道最大差异为 `2^b − 1`。从第一页连续遍历至 `exhausted` 后才满足这一覆盖保证。每页包含 `exposure-cover.json`，有后续时还包含游标，续跑会核对解码后的观测、曝光参数及分箱宽度。

投影命令将已有同尺寸提案夹到可行范围。能产生同一观测的提案逐像素保留。两条命令都输出每张候选对应的长曝光画面，并在写入前核对逐像素回放。枚举顺序按像素和值排列，相容光栅可以有噪声，逐像素覆盖本身不能判定人脸清晰度或人眼外观。参数及评测见[单图人像候选说明](../../../docs/portrait-candidate-set.md)。

可加 `--capture-error gray max-channels`，允许有限数量的通道出现有限灰阶的观测误差。两个限制同时生效。参数放在枚举的张数后、上一页目录前，或放在投影的长曝光容差后、提案前。续跑须沿用同一限制。清单记录每张输出的最大灰阶误差和实际改变的通道数。此时完整集合由 `exact-lower.png`、`exact-upper.png`、`lower.png`、`upper.png` 和通道数上限共同定义。

```powershell
$first = & $exe --short-exposure-cover .\source.png .\outputs 1 31 5 3 12 --capture-error 2 256
& $exe --short-exposure-cover .\source.png .\outputs 1 31 5 3 12 --capture-error 2 256 $first
& $exe --short-exposure-project .\source.png .\outputs 1 31 5 --capture-error 2 256 .\candidate-a.png
```

可加 `--short-offset dx dy` 指定整数位移。短曝光候选中 `(x,y)` 对应传感器中的 `(x+dx,y+dy)`。候选保持原坐标，传感器之外的候选像素可取任意值。重叠区域必须非空。枚举生成的边界图采用候选坐标，续跑须沿用同一偏移。输出的 `sensor_short` 是包含边界补值的短曝光传感器画面，将它和 `companion` 混合即可验算原观测。

```powershell
$first = & $exe --short-exposure-cover .\source.png .\outputs 1 31 5 3 12 --short-offset -2 1
& $exe --short-exposure-cover .\source.png .\outputs 1 31 5 3 12 --short-offset -2 1 $first
& $exe --short-exposure-project .\source.png .\outputs 1 31 5 --translation-radius 2 .\candidate-a.png
```

`--translation-radius` 只适用于投影，取值为 0 到 8。程序遍历横纵各在给定范围内且有重叠的整数偏移，为每张提案选择像素平方改动最小的结果。改动相同时依次按偏移长度、纵向偏移、横向偏移排序。它可以和 `--capture-error` 同时使用。清单为每张输出记录所选偏移、重叠像素数、平方改动量和回放画面。范围含多个偏移时，各偏移的可行集合需要取并集。需要完整枚举时，对每个固定偏移分别运行分页命令。

如果观测有未覆盖或裁切后填充的像素，可添加 `--sensor-mask mask.png`。遮罩和观测同尺寸，在传感器坐标中用 `255` 标记实际观测、用 `0` 标记无观测。位移后映到无观测位置的候选像素取值为 `[0,255]`，不占用误差额度。此选项可和位移、投影位移搜索以及误差额度同用。输出的 `sensor_short` 用原观测值为无观测位置构造回放占位。续跑还会比较 `sensor-mask.png` 的解码像素。

```powershell
$first = & $exe --short-exposure-cover .\source.png .\outputs 1 31 5 7 4 --sensor-mask .\valid.png
& $exe --short-exposure-cover .\source.png .\outputs 1 31 5 7 4 --sensor-mask .\valid.png $first
& $exe --short-exposure-project .\source.png .\outputs 1 31 5 --sensor-mask .\valid.png .\candidate-a.png
```

投影还可加 `--paired-display landmarks.onnx paired.json`，用于从同一糊图的成对候选与独立投影中选默认展示。`paired.json` 是 UTF-8 的路径数组，相对路径以该文件所在目录为准。每条路径按同一底图时刻对应一份投影提案。程序先完成独立回放，再用糊图比较细频和拟合回放误差，两项都改善才检查五官。双向关键点检验要将备选判在同一外观内，并保留与其它时刻已确认的差别。每次最多更换一个时刻的默认图。

```powershell
& $exe --short-exposure-project .\source.png .\outputs 1 31 5 --capture-error 2 128 --sensor-mask .\valid.png `
  --paired-display .\hr-nosa-wflw-geometry.onnx .\paired.json .\proposal-1.png .\proposal-2.png
```

`exposure-cover.json` 的 `display.outputs` 每个时刻只列一张 `primary`。`paired` 和 `independent` 指向同一时刻可切换的两份像素图，相同像素共用一个文件。独立回放及其见证仍记录在顶层 `outputs`。

配合 `--paired-display` 加上 `--joint-display` 可同时更新多个时刻。独立候选的细频必须提高，且五官仍通过同一外观检查。如果近似拟合回放变差不超过 `0.0006`，可用更好的整数相机回放支持该候选。整数回放先比较最大灰阶误差，再比较受影响颜色通道数，并在同一遮罩和该次投影使用的位移下计算。搜索选择合计改善最大的可行组合，保留原代表间所有已确认的外观差别。

```powershell
& $exe --short-exposure-project .\source.png .\outputs 1 31 5 --capture-error 2 128 --sensor-mask .\valid.png `
  --paired-display .\hr-nosa-wflw-geometry.onnx .\paired.json --joint-display .\proposal-1.png .\proposal-2.png
```

联合模式在 `display.replacements` 记录全部变动的时刻、证据类型以及整数误差。`capture_before` 和 `capture_after` 依次给出最大灰阶误差及受影响的颜色通道数。每个时刻的两份版本仍可从 `display.outputs` 取得。

### 覆盖两个整数位移的相容原像

```powershell
& $exe --two-tap-cover observation.png motion-cover 12 0 32 8
```

参数依次为观测、输出目录、横纵位移、期望的最大通道误差和候选上限。等权采样允许交换两端，回执记录规范化位移。候选上限为 1 至 64，观测方向的任一位移分量至多等于对应传感器尺寸。清晰画面在传感器长宽上分别加位移绝对值。

每个 `candidate-*.png` 和两幅见证图均在写入前复算，要求观测逐像素一致。`exposure-cover.json` 记录单张最优半径、按候选配额取得的分区半径和是否达到期望半径。两幅见证图用于复现这个模型允许的最大像素差。`candidate_budget_radius_lower_bound_gray` 记录由相互独立的采样路径证明的半径下界。该值与分区半径相同时，此配额下的半径已经最优。若观测无法按声明位移精确回放，`feasible` 为 `false`，输出列表为空。像素级覆盖只适用于这两个等权采样的成像模型。[算法与覆盖证明](../../../docs/portrait-candidate-set.md#同一清晰画面经过两个整数位移)

可在命令后加 `--destripe`。工具从原观测确定的中点图生成低响应频率抑制的指导图，再为每个分区选择与指导图最接近的相容代表。选取时同时保持原有覆盖半径和每对采样取整前的和值，回执记录 `null_stripe_suppression`。这项操作适用于声明的位移成像。[去条纹求解](../../../docs/portrait-candidate-set.md#保持覆盖半径的去条纹代表)

### 测量相容原像的局部对比度

```powershell
& $exe --two-tap-contrasts D:\cases\source.png D:\cases\contrast-run 12 0 D:\cases\contrasts.json
```

清单包含一至十六项局部对比度。每项由两个等面积的矩形定义，坐标为扩展后的清晰像素网格中的 `[x, y, width, height]`。

```json
{
  "max_deviation_gray": 24,
  "subdivisions_per_side": 3,
  "contrasts": {
    "right-lid": {"positive": [305, 221, 28, 6], "negative": [305, 238, 28, 6]}
  }
}
```

`max_deviation_gray` 默认为 255，表示在声明位移下的全部相容量化光栅。较小的设置将每个像素通道限制在去条纹代表附近。`subdivisions_per_side` 默认为 1，可设至 16。提高该值会从代表到两个极值之间加密取样，输出仍逐像素回放观测。用 `gray_normalizer` 除对比度整数，可得到两个矩形的平均亮度差。回执记录极值、使极值成立的图像，以及该项对比度至最近样本的最坏距离上界 `contrast_cover_radius_upper_bound`。[精确范围及取整依据](../../../docs/portrait-candidate-set.md#局部对比度范围和取样覆盖)

当有两至四项且所有矩形面积相同时，可设置 `"joint_cover": true`。回执的 `joint.directions` 列出符号组合及其可精确回放的极值图。`joint.anchor_l1_radius` 是首图的最坏总差。`axis_bank_linf_radius` 和 `joint_bank_linf_radius` 分别给出只保留单项成图、加入联合成图时的最坏联合误差界，均按找同一张候选并取所有部位中的最大差计算。两组界都除以同一个 `gray_normalizer` 可换算成灰阶。[联合范围证明](../../../docs/portrait-candidate-set.md#多项局部对比度的联合覆盖)

### 从一张观测搜索两段位移

```powershell
& $exe --two-tap-blind observation.png blind-motion-cover 18 3
```

最后两个参数是横纵位移的绝对值上限和最多输出的位移数，分别接受 1 至 64 和 0 至 64。配额为零时只列出位移。清单包含所检验的位移数量、所有精确相容的位移和倒谱排序分。每个入选位移输出一张去条纹原像，并记录单张代表的最优像素覆盖半径。`all_compatible_offsets_represented` 表示所有相容位移均有成图，`feasibility_device` 记录筛查所用设备。兼容的 OpenCL 核显或独显可加速大图筛查，小图和 OpenCL 不可用时使用 CPU。[搜索和证明边界](../../../docs/portrait-candidate-set.md#位移未知时的单图搜索)

### 使用不同权重的两段曝光

```powershell
& $exe --weighted-two-tap observation.png weighted-fixed 4 -3 1 2
& $exe --weighted-two-tap-blind observation.png weighted-search 18 2 1 2
```

固定模式接收位移 `dx dy`。搜索模式接收绝对位移上限和候选上限，参数范围同等权搜索。两个命令的最后两个参数分别是原位置和位移位置的整数权重，各为 1 至 16。固定模式额外保存 `guide.png`，权重或位移无解时只保存观测和回执。搜索模式列出该组权重下所有精确相容位移，按倒谱分数保存配额内的候选。回执中的 `minimum_guide_radius_gray` 是该候选在精确回放前提下，距其反卷积参考图的最小最大通道差。`feasibility_ms` 记录搜索模式用于位移可行性筛查的时间。[公式和判断范围](../../../docs/portrait-candidate-set.md#两段曝光使用不同权重)

### 连续匀速位移的精确回放

```powershell
& $exe --box-motion observation.png motion-fixed 1 -1 7
& $exe --box-motion observation.png motion-proposal 1 -1 7 clear-proposal.png
& $exe --box-motion-blind observation.png motion-search 3 14 12 4
```

固定模式接收整数步长和 2 至 16 次等权采样。两轴的总位移跨度分别不能超过观测的宽和高。可选引导图须覆盖比观测按两轴跨度扩大的 RGB8 栅格，坐标按规范化步长排列。找不到逐像素相容解时只输出观测和回执。有解时保存引导图及精确回放的候选，`minimum_guide_radius_gray` 记录对引导图的最小最大通道差。

盲搜只需糊图。四项参数依次是单步位移上限、采样次数上限、最多精确检查的模型数和最多输出的候选数，范围分别为 1–6、3–16、0–64 和 0–64。先用相邻窗口能有的最大亮度变化排除部分模型，再按倒谱谐波排列，逐项检验至配额用完。未精确检查的模型没有 `feasible` 字段。输出候选预算为零时只列模型。各候选的 `guide_response_device` 记录反卷积响应的设备，较大的栅格优先用可用的 OpenCL GPU，前缀和求解及精确回放由 CPU 处理。[整数窗口的相容条件](../../../docs/portrait-candidate-set.md#连续匀速位移的整数窗口)

```powershell
& $exe --box-motion observation.png motion-bounded 1 -1 7 --capture-error-gray 20
& $exe --box-motion-blind observation.png motion-clean-guide 3 14 7 3 --capture-error-gray 20 --guide-observation descreened.png
```

`--capture-error-gray` 接受 0 至 255，限制回放与观测间的最大通道差。每个入选模型先求最小回放误差，再按这个最小误差投影到引导图附近。可行候选的 `minimum_capture_error_gray` 及 `replay` 字段分别记录最小误差和回放 PNG。在上限内无解的已检查模型记录 `minimum_capture_error_lower_bound_gray`。盲搜仍沿倒谱顺序使用配额，最小误差针对各自的成像参数。可选的 `--guide-observation` 从同尺寸去纹图构造反卷积引导，回放仍对原输入计算。提供清晰尺寸的 `guide.png` 时使用位置参数。

```powershell
& $exe --box-motion observation.png motion-with-guide 1 -1 7 clear-proposal.png --capture-error-gray 25 --guide-error-gray 30 --guide-mask facial-regions.png
```

固定模式可对位置参数提供的清晰引导设置 `--guide-error-gray`。该值为 0 至 255。可选的 `--guide-mask` 采用同尺寸二值 PNG，255 的像素受限，0 的像素可自由调整。不给遮罩时约束引导图全部像素。省略回放上限时要求精确回放。回执中的 `guide_error_gray` 记录受限像素的最大通道差，`minimum_capture_error_gray` 记录在这组约束下能达到的最小回放误差。

### 联合拖影和失焦

```powershell
& $exe --compound-motion observation.png motion-defocus 0 1 5 4 25 clear-proposal.png 28 96 --guide-mask facial-regions.png --initial previous-candidate.png
& $exe --compound-motion observation.png motion-defocus-xy 0 1 5 8 17 clear-proposal.png 28 88 --sigma-y 3 --guide-mask facial-regions.png
```

在位移等权曝光前应用截断高斯失焦。位置参数指定横向标准差，随后依次为目标回放误差、清晰引导、引导改动上限和迭代次数。纵向标准差默认与横向相同，可用 `--sigma-y` 指定。两轴各接受 0 至 10 像素，0 表示该轴不做失焦。迭代次数是 1 至 1024。引导和可选的初始图使用匀速运动的清晰画布尺寸。可选二值遮罩只限制选中像素，省略时约束整个引导画布。

保存用于复算的完整 `candidate.png`、裁去高斯扩展带的 `portrait.png` 和从完整画布回放的 `replay.png`。`within_target` 表示实际保存图达到了指定阈值。有限迭代未达到阈值时仍输出供核验，回执同时记录保守回放下界和实际误差。`portrait_region_xywh` 标出完整画布内的可见区域。显式指定 `--sigma-y` 时，回执用 `compound-motion-v2` 格式并在 `defocus_sigma_xy` 中按横纵顺序记录两个尺度。[回放与下界](../../../docs/portrait-candidate-set.md#联合拖影和失焦的回放界限)

### 融合同一时刻的带符号细节

`--fuse-regional-detail` 使用 512×512 的糊图、二值传感器遮罩、同一时刻的初始提案、均值区域提案和偏重最弱区域的提案，以及对侧时刻的初始底图。后三个模型提案与对侧底图都由同一张糊图派生。命令使用在实拍配对上拟合的固定系数，每个像素的三色通道共用有界亮度改变量。保留遮罩外的像素，并在面部区域边缘平滑减弱改变量。

```powershell
.\PortraitCandidates.exe --fuse-regional-detail .\source.png .\mask.png .\initial-2.png `
  .\mean-regions-2.png .\worst-regions-2.png .\opposite-2.png .\detail-2.png
```

输出可和该时刻的原候选一起交给 `--short-exposure-project` 复核。Windows 构建使用现有 OpenCV 和固定系数即可离线运行此步骤。[实验与复核记录](../../../docs/portrait-native-paired-evaluation.md#根据观测与同一时刻的多个提案拟合细节)

### 沿五官边缘补偿细节

给定对齐的 512×512 糊图、二值传感器遮罩，以及由糊图生成的一张时刻候选，`--enhance-directional-detail` 分别校正穿过边缘和沿边缘的亮度变化。两档均使用实拍配对拟合的固定系数。保留底图和 `profile` 的轻度结果，可另用 `strong` 生成强度较高的备选，再把提案送入 `--short-exposure-project`。强档在软边对照中也会增强过冲。[两档强度和留出复测](../../../docs/portrait-native-paired-evaluation.md#沿五官边缘法向和切向补偿细节)

```powershell
.\PortraitCandidates.exe --enhance-directional-detail profile .\source.png .\mask.png .\baseline.png .\profile.png
.\PortraitCandidates.exe --enhance-directional-detail strong .\source.png .\mask.png .\baseline.png .\strong.png
```

`--enhance-phase-detail` 从同一糊图的四个时刻候选预测双眼、鼻和口的亮度细节。`phase` 为从 0 开始的时刻序号。传入该时刻的底图和按生成顺序排列的四张均值区域候选，所有图须在同一 512×512 坐标。`VAPHS01` 系数文件在本地读取。生成只调整有效传感器区域，并保留已有输出文件。

```powershell
.\PortraitCandidates.exe --enhance-phase-detail .\contrast.bin 2 .\source.png .\mask.png .\baseline-2.png `
    .\moment0.png .\moment1.png .\moment2.png .\moment3.png .\proposal.png
```

该命令生成一张提案。已有的 `--short-exposure-project` 可以接收该文件，校验及投影到声明的曝光约束。[配对验证与系数](../../../docs/portrait-native-paired-evaluation.md#分解亮度频段并约束相位预测)

### 核验两张短曝光候选的共同回放

`--short-exposure-pair-project` 输入两张同坐标候选，短曝光权重对这两张分别生效。程序求两张图的像素平方总改动最小的相容解，输出各自的短曝光 PNG、两者共用的长曝光画面和实际回放。多组提案按传入的相邻两张成对处理。清单报告各自的平方改动和共同回放误差。这里用于判断两个候选能否在声明的模型内共同成像。

```powershell
& $exe --short-exposure-pair-project .\source.png .\outputs 1 30 5 .\first.png .\second.png
& $exe --short-exposure-pair-project .\source.png .\outputs 1 30 5 --capture-error 2 128 .\first.png .\second.png
```

例中两张短曝光各占 `1/32`，共享长曝光占 `30/32`。第二条命令允许最多 128 个传感器颜色通道偏差不超过 2 灰阶。误差预算按回放的标量颜色通道计数，同一通道上的两张候选可能都被调整。只要原提案在该模型内可以共同回放，两张图都按原像素输出。两张图也可能是同一观测下各自相容的替代解释，因此共同回放失败本身不能排除任何一张单独作为原像。[模型与最小改动](../../../docs/portrait-candidate-set.md#两个清晰时刻共用长曝光)

较大的精确投影优先尝试兼容的 OpenCL GPU，设备不可用或运行失败时由 CPU 计算。开启稀疏误差额度时，CPU 按全部通道选出可减少改动最多的分配。回执的 `backend` 字段记录每对提案实际使用的投影后端，写入 PNG 前仍会在 CPU 上根据三张实际输出核算回放。

### 保留四张候选的像素差

`--short-exposure-shared-project` 接收四张已配准并满足回放预算的 RGB8 底图，以及四张各自的细节修正提案。底图按第 1、4 张和第 2、3 张成对回放。每个有效颜色通道在四张图上增减同一个整数，选择使四图与各自提案的总平方误差最小的改变量。每对原有的逐通道回放误差都不能增大。传感器遮罩只接受 0 或 255，值为 0 的像素沿用底图。

```powershell
& $exe --short-exposure-shared-project .\source.png .\valid.png .\outputs 1 30 5 2 128 `
  .\base-1.png .\base-2.png .\base-3.png .\base-4.png `
  .\proposal-1.png .\proposal-2.png .\proposal-3.png .\proposal-4.png
```

例中一对候选中的短曝光各占 `1/32`，长曝光占 `30/32`，各对独立限制 2 灰阶和 128 个误差通道。输出包括四张候选、两对的长曝光与实际回放，以及共同改变量被边界限制的颜色通道数。遮罩外的回放值用于生成可行占位，不计入传感器误差。

可在八张图的路径前加 `--retain-separation 50`，让每张候选继续向各自提案靠近。共同修正完成后，程序对每对候选施加等量反向的整数变化。两对长曝光和回放像素保持原值。对底图中有差异的任意两张图，每个有效颜色通道保持原来的大小关系，差值至少达到原差值乘以百分比并向上取整。允许 `0` 到 `100`。`0` 允许原有差值收拢为零，`100` 允许原有差值增大。原值相等的通道也可以形成新差值。该约束描述像素，不衡量人眼可辨认的五官差异。

在共同修正给定的两对曝光和不变的条件下，第二步选择四张候选与各自提案的像素平方总误差最小的整数解。遮罩外沿用底图。`configuration.retained_separation_percent` 记录阈值，`phase_refined_channels` 记录至少一对候选发生反向修改的颜色通道数。

`--preserve-block-means 12` 可代替 `--retain-separation`。这个模式将图像从左上角切成边长 2 至 64 像素的方块，图像最右侧和最下侧按实有尺寸处理。每张图每块的三个颜色通道均值与共同修正结果完全相同。块内各像素可独立调整，两张短曝光仍在对应颜色通道上等量反向改动，长曝光和回放保持原值。遮罩外沿用底图。程序在这些条件下最小化四张图与提案的总像素平方误差，`configuration.mean_block_side` 记录边长。

```powershell
& $exe --short-exposure-shared-project .\source.png .\valid.png .\outputs 1 30 5 2 128 --preserve-block-means 12 `
  .\base-1.png .\base-2.png .\base-3.png .\base-4.png `
  .\proposal-1.png .\proposal-2.png .\proposal-3.png .\proposal-4.png
```

## 对多张候选做严格回放筛选

`--select-by-replay` 对同一张糊图的首选和一个或多个原始备选进行比较。输入都在同一 512×512 对齐坐标下。近似备选的拟合权重须大于 0.50，回放误差须不高于首选，测得的脸部带通强度须至少为糊图的 1.20 倍、至多为首选的 1.40 倍，才可替换为单张。上限用于减少屏摄细纹重新进入单张结果的情况。没有合格替换时，沿用已有的五官差异和回放条件挑选第二张，同时要求它达到糊图的 1.20 倍带通强度。同一类备选中优先选回放误差最低的，误差相同时沿用参数顺序。没有合格备选时输出首选。

```powershell
& $exe --select-by-replay .\hr-nosa-wflw-geometry.onnx .\source.png .\primary.png .\outputs .\alternate-a.png .\alternate-b.png
```

`selection.json` 的 `compared_alternate_index` 为报告所用备选在参数列表里的位置，从 1 开始。`selected` 沿用 `codeformer` 和 `amd` 两个字段名，分别代表所给首选和该备选。输出图使用所选输入候选的像素。[独立配对评测](../../../docs/portrait-native-paired-evaluation.md)

## 合并三路形状候选的细节

`--combine-detail-consensus` 接收同一首图回贴出来的三张 512×512 对齐候选，逐通道取三者中值。只需本地输入，在指定的新路径写一张 PNG。

```powershell
& $exe --combine-detail-consensus .\fixed-points.png .\shape-a.png .\shape-b.png .\combined.png
```

### 重组同一曝光的两个候选

`--recombine-exposure` 接收由同一张糊图生成的两个 512×512 对齐候选。用本地 HR-noSA 定位双眼和嘴，分别双向交换对应区域。两张输出使用相同的羽化遮罩，在线性 RGB 中一边增加的量恰好从另一边扣除。因此在等权曝光模型下，两张图的逐像素平均在量化前保持一致。保存在 8 位 PNG 后存在舍入误差。该命令可为一对输入各生成一对眼部图和一对口部图。

```powershell
& $exe --recombine-exposure .\hr-nosa-wflw-geometry.onnx .\phase-1.png .\phase-7.png .\exchanges
```

鼻部点位偏移过大、羽化边缘周围的颜色差过大或区域尺寸异常时会跳过相应结果。没有有效像素变化时也只写回执。`selection.json` 记录每个区域的状态、有效输出、修改的像素数以及量化前后平均值的误差。可在命令末尾追加 `first.png second.png output-directory`，复用关键点模型。[配对验证](../../../docs/portrait-native-paired-evaluation.md)

中值合并减少单一路线独有的改动。用于评测的展示规则及独立配对结果另有记录。[配对评测](../../../docs/portrait-native-paired-evaluation.md)

## 按五官组合多张候选

`--compose-local-donors` 接收同一张糊图衍生的对齐底图和三张供体，尺寸均为 512×512。参数文件的四行依次对应画面左眼、右眼、鼻和嘴，每行按所给供体顺序列出三项权重。剩余权重分配给底图。脸部软窗外保持底图像素，重叠处利用归一化的软窗混合。结果写入一个新 PNG 路径。

```json
{
  "schema": "portrait-local-donors-v1",
  "weights": [[1, 0, 0], [0, 0.5, 0.25], [0, 0, 0], [0, 1, 0]]
}
```

```powershell
& $exe --compose-local-donors .\weights.json .\baseline.png .\first.png .\second.png .\third.png .\mixed.png
```

权重由调用方提供。该命令只完成本地像素组合。[配对评测](../../../docs/portrait-native-paired-evaluation.md)

## 限制候选的细带强度

`--cap-fine-band` 接收一张 512×512 对齐候选和以归一化亮度表示的细带 RMS 上限。程序只在脸部软窗内调整亮度，保持每个像素的 BGR 通道差。上限由调用方提供。结果写入一个新 PNG 路径，标准输出同时报告 `target_rms`、`output_rms` 以及在 2% 容差内是否达到目标的 `reached`。窗外细节、每像素限幅和整数化都可能使设定上限无法达到。

```powershell
& $exe --cap-fine-band .\candidate.png 0.025 .\limited.png
```

## 单张模糊图的曝光校正

`--normalize-exposure` 在生成候选之前运行，输入为一张已对齐的 512×512 BGR 图像。参数文件由公开配对数据的离线训练生成。此模式使用 C++ 和 OpenCV 估计亮度及色偏，需要提供研究参数文件，无需加载关键点模型。示例将得到一张新路径下的 PNG，可送入原生人像生成器。

```powershell
& $exe --normalize-exposure .\exposure-model.json .\source.png .\corrected.png
```

标准输出为一行 JSON，包含 `applied`、BGR 三通道 `gain_bgr`、`black_level`、是否触发校正的打分 `evidence`，以及 `recovered_grid`。采样网格未检出时为 0，低于校正阈值时输出像素与输入相同。

参数文件包含 99 项的 `center`、`scale` 和每行 99 项的 `centers`。设特征长度为 99、基函数个数为 K，`weights` 为 (100+K)×4 数组，`classifier` 长度为 100+K，`gate_limit` 为标量。设计向量依次为常数 1、中心化后的特征、RBF 响应。研究参数由 CelebA 配对拟合，保存于本机评测目录。公开样本及由其拟合的本轮参数用于研究评测。[评测与限制](../../../docs/portrait-native-paired-evaluation.md) · [CelebA 数据使用协议](https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html#agreement)

## 已生成候选的亮度匹配

`--match-candidate-tone` 接收同一糊图生成的两张 512×512 对齐彩色图。先给需要调整的候选，再给作为亮度参照的候选。命令在对数线性颜色空间计算两张图的低频差异，从脸部中央向边缘渐变应用到第一张图。像素位置和局部细节来自第一张图。命令只读本地图片，结果写入一个新 PNG 路径。

```powershell
& $exe --match-candidate-tone .\candidate.png .\guide.png .\tone-matched.png
```

`--condition-candidate-tone` 也使用两张 512×512 对齐彩色图。它将参照和候选的 BGR 差值按给定像素尺度平滑，再在脸部软窗内向候选加入有限的低频校正。尺度取 4 到 24。窗外像素逐个保持，输出使用新路径。对屏拍的试验使用从同一输入测得周期后得到的去纹图作为参照。

```powershell
& $exe --condition-candidate-tone 6 .\candidate.png .\depatterned-observation.png .\conditioned.png
```

`--bound-candidate-contrast` 接收同一张 512×512 对齐模糊图，以及由它生成的中分位候选和放大候选。`range` 按中分位候选的局部亮度范围压缩细节，`edge` 同时扣除缓慢变化的明暗残差，并根据模糊图的梯度保护边缘。三通道共用同一整数偏移。中分位与放大候选相同的位置保持原像素。结果写入新的 PNG 路径。

```powershell
& $exe --bound-candidate-contrast range .\observation.png .\center.png .\amplified.png .\bounded.png
```

`--move-detail-band` 在 512×512 对齐候选的眼、鼻、嘴窗内只移动细节频带，再把差值加回原图。形状 JSON 的 `raw` 和 `first` 各含 98 个 `[x,y]` 坐标，分别来自原糊图和同图生成的第一候选。`phase` 取 0 到 3，同组四个位置交替改变位移方向。`gain` 只增强细节，`compact`、`wide`、`crossed`、`tangent` 对应小幅法向、宽幅法向、左右异号及切向位移。图在部位窗外保持原像素，结果写入新 PNG。四时刻原生曝光检验由后续候选筛选处理。

```powershell
& $exe --move-detail-band compact 0 .\shapes.json .\phase0.png .\detail0.png
```

此研究模式使用固定校正强度。评测中不同候选的效果有差异，可将输出送入同一糊图的回放筛选，核对是否适合作为单张结果。[配对评测](../../../docs/portrait-native-paired-evaluation.md)

## 已生成候选的屏拍颜色校准

`--calibrate-capture-color` 在同一 512×512 BGR 对齐坐标下读取原始拍摄图和已生成的候选。用两张图的亮度分位数及相应色差统计，估算线性 B、R 通道相对于 G 的校正值。校正只在脸部软窗内改变色度，保留候选的逐像素 8 位灰度。任一图有效像素不足时输出原候选。

```powershell
& $exe --calibrate-capture-color .\capture-color.json .\source.png .\candidate.png .\corrected.png
```

指定一个新输出文件。命令打印 `log_gain_blue_red` 两个对数增益。模型 JSON 的 `schema` 为 `portrait-capture-color-quantiles-v1`，`center`、`scale` 各有 28 项，`bias` 有两项，`weights` 为 28×2。该模式用于屏拍配对校色研究，运行时仅读取本地 JSON 和图像。[配对验证](../../../docs/portrait-native-paired-evaluation.md)

## 已生成候选的局部几何校正

`--calibrate-capture-geometry` 读取原始观察、由同一观察生成的两路去纹图和一张既有候选。四张图都使用同一 512×512 BGR 对齐坐标。程序从两档亮度频带测量局部位移，再用配对标定的模型预测每个窗口的有限修正量。像素经连续位移场从原候选重采样，脸部软窗外保持原样。

```powershell
& $exe --calibrate-capture-geometry .\geometry.json .\source.png .\guide-a.png .\guide-b.png .\candidate.png .\corrected.png
```

模型 JSON 的 `schema` 为 `portrait-capture-geometry-linear-v1`，`center` 和 `scale` 各有 31 项，`bias` 有两项，`weights` 为 31×2。研究命令仅使用本地输入，结果存到新的 PNG 路径。[配对验证与选择限制](../../../docs/portrait-native-paired-evaluation.md)

## 选择规则和输出

- 默认保留 CodeFormer。同时展示 AMD 要求其回放误差不超过 CodeFormer 加 0.007，清晰度至少为 CodeFormer 的 96%，并有一个区域同时通过位移和像素检验。区域扣除整体相似变换后的平均位移须大于 3 像素。以主候选关键点覆盖区域外扩 8 像素计算亮度带通差异，原幅度差的均方根须达到 1.5 个灰阶，按局部带通强度归一化后的均方根须达到 0.25。`visible_shape_difference` 记录这两项检验的联合结果。
- 满足回放条件且没有通过联合形状检验的区域时，程序在共同的模糊和曝光模型下拟合 AMD 的混合系数。`--fit-duplicate` 开启后，系数大于 0.5 时展示 AMD，否则展示 CodeFormer。输出始终是原候选的像素。这个系数衡量重投影吻合度，身份保真度仍需用独立清晰图评价。
- `selection.json` 中 `selected` 是实际展示顺序，`previous_rule_selected` 是默认规则，`fitted_duplicate_rule_selected` 是启用近重复拟合时的顺序，`fit_duplicate_enabled` 记录本次开关。
- `clarity` 是脸部带通响应的均方根，`clarity_vs_source` 是相对于输入的比值。`replay_error` 是在 128×128 亮度图上、脸部特征区域内测得的截断残差。曝光或特征区有效像素不足时误差为 `null`，对应回放图也为空。
- `candidate-1.png` 和可能的 `candidate-2.png` 对应实际展示的候选。`observed-luminance.png` 与 `candidate-*-replay.png` 供直接核对观测和评分用回放。

## 为候选库保留外观代表

`--cover-shapes` 接受已对齐的 512×512 BGR 候选。先保留首张，再从其余图中补入离已保留图最远的一张，直到每张输入和至少一张代表的实测五官距离都在指定半径内。半径可取 0 到 2。距离取左右眼、鼻和口中最远的区域，以亮度带通响应计算。如果只有一张图在该区域有明显结构，该区域距离计为 1。

```powershell
& $exe --cover-shapes 0.10 .\cover-output .\primary.png .\alternative-1.png .\alternative-2.png
```

输出的候选 PNG 与对应输入像素一致。`selection.json` 中的 `outputs` 按保留顺序列出原输入序号及文件名。`nearest_input_index` 和 `measured_distance` 为每张输入列出最近代表的原输入序号及距离。所有序号从 0 开始。该半径只约束候选库中已生成的图和上述距离，外观评审仍需与可能的清晰原像比较。

## 在原结果后追加有观测支持的候选

`--extend-shape-cover` 接收原始糊图和同一 512×512 对齐坐标的一组候选。开头指定数量的候选按原顺序输出，默认最多追加一张。程序允许小幅平移和模糊回放，在分开的图块拟合及检验亮度。追加图要求脸部细频不低于糊图，回放误差不超过原结果最小误差加给定容差，而且与每张原结果的五官带通距离均大于半径。若有多张满足，优先保留能覆盖较多相近且有观测支持的备选的候选，降低近重复簇的权重。

```powershell
& $exe --extend-shape-cover 0.055 0.028 1 --landmarks .\hr-nosa-wflw-geometry.onnx .\source.png .\outputs .\primary.png .\alternative-1.png .\alternative-2.png
```

可选 `--landmarks` 使用本地 HR-noSA 对追加图和每张原结果再做一次关键点及局部像素差异检验，全部通过才追加。`selection.json` 记录 `landmark_checks`、各输入的 `replay_errors`、到原结果集合的最短距离 `distance_to_protected` 及实际输出。输出直接使用所选候选像素。回放容差采用 0 到 1 的亮度标度。[配对验证](../../../docs/portrait-native-paired-evaluation.md)

```powershell
& $exe --extend-shape-cover 0.055 0.028 1 --max-additions 3 --landmarks .\hr-nosa-wflw-geometry.onnx .\source.png .\outputs .\primary.png .\alternative-1.png .\alternative-2.png
```

显式传入 `--max-additions` 时，每接受一张就更新覆盖距离。新图必须与全部已输出图满足距离门槛。启用 `--landmarks` 时，还需要逐对通过关键点及局部像素检验。被拒绝后继续尝试其他候选，能通过多少张就输出多少张。`0` 只输出指定的开头候选。该模式用 `pair_checks` 记录逐对结果，用 `max_additions` 记录追加上限。

可同时启用 `--close-separation` 复核中频轮廓接近的候选。先按通常半径追加。还有名额时，使用指定的小半径找备选，并交换比较顺序，对每一张已展示图做双向关键点及局部像素检验。回放、细频与追加数量门槛沿用同一设置。该选项要求提供 `--max-additions` 与 `--landmarks`，指定半径须大于零且小于通常半径。

```powershell
& $exe --extend-shape-cover 0.055 0.028 1 --max-additions 4 --close-separation 0.025 `
    --landmarks .\hr-nosa-wflw-geometry.onnx .\source.png .\outputs .\primary.png .\alternative-1.png .\alternative-2.png
```

回执中的 `standard_count` 包含原展示和通常阶段追加的候选。此索引之后的输出通过小半径阶段，两个比较方向都记录在 `pair_checks`。

生成器能分开渲染五官位移和有符号亮度修正时，可用 `--geometry-controls` 复核亮暗过冲。提供 UTF-8 JSON 字符串数组，按候选顺序为每张图指定一张同坐标的 512×512 控制图。控制图保留该候选的底图与位移，撤掉单独叠加的亮度修正。若一张候选没有这类亮度修正，控制图可使用候选自身。相对路径以 JSON 文件所在目录为基准。

```powershell
& $exe --extend-shape-cover 0.055 0.0006 1 --max-additions 4 --close-separation 0.025 `
    --landmarks .\hr-nosa-wflw-geometry.onnx --geometry-controls .\controls.json `
    .\source.png .\outputs .\primary.png .\alternative-1.png .\alternative-2.png
```

启用后，拟追加图与每张已展示图的控制图之间，五官带通距离须超过可用的最小半径。控制图的双向关键点差异不足时，工具先从脸外围校正整体平移及旋转，再用部分亮度块拟合局部位移。用未参与拟合的像素验证该位移能否同时降低亮度误差和两个色差通道的合计误差。`geometry_control_checks` 记录候选序号、控制图的距离与是否通过复核，启用色差复核时还记录 `color_displacement`。回放和清晰度使用完整候选，输出也使用完整候选。此检查适用于能分开渲染几何和亮度修正的生成器。[配对验证](../../../docs/portrait-native-paired-evaluation.md)

## 固定数量时复核已有候选

```powershell
& $exe --refine-representatives 2 .\hr-nosa-wflw-geometry.onnx .\source.png .\outputs .\face-1.png .\face-2.png .\alternative.png
```

保持展示数量和位置，最多替换其中一张。备选的五官带通距离需接近拟替换的图，脸部细频需接近糊图及旧候选。将脸区分成四组交错图块，每次用其中三组为旧候选拟合同一个模糊、平移及亮度变换，锁定参数后分别回放旧图和备选，用剩下一组比较误差。四组都达到至少 3% 且至少 0.00015 的改善后，再用 HR-noSA 验证两张是否落在同一外观组、备选是否与其他已展示图不同。`selection.json` 的 `replacement` 包含被替换与新候选索引、五官距离及四组回放改善。没有达标替换时为 `null`。回放分数衡量与输入的吻合程度。[配对验证](../../../docs/portrait-native-paired-evaluation.md)

可用 `--refine-clear-representatives` 检查同一外观组中更清晰的候选。先给要复核的原代表数量和应保护的追加数量，再按原代表、已追加候选、其余候选的顺序列出文件。输出保持原显示数量，每次至多替换一张原代表。

```powershell
& $exe --refine-clear-representatives 1 1 .\hr-nosa-wflw-geometry.onnx .\source.png .\outputs `
    .\primary.png .\previous-addition.png .\alternative.png
```

在双眼、鼻和口测量与粗边缘同向的细梯度，要求候选在至少两个部位有清晰度提升。四折回放确认它与原图的吻合度。关键点及局部像素检查保留已有的五官差异。替换后若会与已追加的外观重复，就保留之前的组合。回执 `replacement` 记录各部位清晰度变化、四折误差变化及容差和最大位移变化。

## 用四时刻共同曝光复核替换

```powershell
& $exe --refine-exposure-representatives .\exposure.json .\outputs
```

此命令用于离线评测。清单使用 UTF-8，相对路径以清单所在目录为准。`source` 和 `landmarks` 分别指向对齐的 512×512 糊图及关键点模型。`baseline` 按时刻列出四张原候选。`shutter` 按同一顺序提供四个总和为 1 的正权重。`candidates` 先列出已展示图，再列出修订图。`displayed` 给出已展示图数量。`families` 每项给出同一四时刻顺序下四个互异的零起始候选索引，只使用展示前缀之后的索引，每个索引只出现一次。

用整组的线性光加权合成拟合基线曝光，在留出的四组像素上用基线相机参数检验候选修订。每次至多替换一个已有代表，保持展示顺序和数量。局部清晰度提升、接近原代表及双向五官差异检查均须通过。`selection.json` 记录实际输出索引，发生替换时还记录修订组编号、四折基线误差、误差变化和容差。曝光回放描述与单张观测的吻合程度。

## 检查整组候选的展示约束

```powershell
& $exe --inspect-appearance-bank 0.055 .\hr-nosa-wflw-geometry.onnx .\source.png .\outputs .\primary.png .\alternative-1.png .\alternative-2.png
```

原糊图与候选使用同一 512×512 对齐坐标。该命令在新建的运行目录写入 `selection.json`。`source_detail` 和 `detail` 是脸区细频强度，`replay_errors` 是配准后的亮度回放误差，`distance` 为两两五官带通距离。`compatible` 要求距离高于给定半径，同时以较早输入的候选为参照通过关键点及局部像素差异检查。两张矩阵均按候选输入顺序排列，对角线分别为 0 和 `false`。这些数据用于复核选图约束。

用 `--distance-only` 替代模型路径时只比较带通距离，`landmarks_enabled` 记录是否检测关键点。

对近邻追加进行复核时，在半径后加 `--directed` 并提供关键点模型。此时 `compatible[i][j]` 以第 `i` 张为参照、以第 `j` 张为待加候选，两个方向分别计算。回执增加 `directed_landmarks`，可以结合带通距离复核通常追加的一次检查，以及近邻追加的双向检查。

示例使用近邻半径，回执同时保留可用于通常半径的两两带通距离。

```powershell
& $exe --inspect-appearance-bank 0.025 --directed .\hr-nosa-wflw-geometry.onnx .\source.png .\outputs `
    .\primary.png .\alternative-1.png .\alternative-2.png
```

仅检查同数量替换时，可在 `--directed` 后加 `--swap-prefix`、已有展示数量和回放容差。候选参数先列出已有展示，再列出备选。首图受保护。回执保留所有图的细频、回放误差和两两距离，并以 `possible_swaps` 标出通过预筛的备选。预筛要求备选至少能替换一张非首图，同时满足细频不下降、回放容差和到其余展示的最小距离。

此模式仅对通过预筛的备选与已有展示做双向关键点检查。两张同属展示、两张同属备选或超出预筛范围的矩阵位置均为 `false`。输出中的 `swap_prefix` 和 `swap_replay_tolerance` 记录计算范围。

## 纹理保护实验

`--texture-guard <model.json>` 包含近重复拟合。仅当拟合会把主候选替换成 AMD 时，程序计算 AMD 的纹理分。分数小于或等于科研模型的固定阈值 **0.5641734981312992** 时接受替换，超过阈值则保留原先选择。模型使用绝对分数，计算过程中只读取 AMD 的候选图。近重复以外的双张展示按原规则处理。

`selection.json` 的 `mode` 记录实际使用的模式，`texture_guard_selected` 记录保护后的选择；以上两条已有规则的结果也分别保留。加载保护模型后记录 `texture_cutoff`。只有需要评估替换时才记录 `replacement_texture_score`，其余情况为 `null`。

科研用的 `texture-guard-v1.json` 包含 96 个线性系数、截距和阈值，可直接由 C++ 读取。训练程序 `train_face_artifact_protection.py` 的 `fit()` 使用 DAEFR 的清晰照片和对应的模拟光学模糊、屏拍退化。160 张照片用于训练，另外 40 张用于校准；每张提供清晰和模糊两个负例、叠加屏纹和模拟屏拍两个正例。特征是在 256×256 图上对亮度和两个色差通道分四个频带，在人脸区域取 16×16 块的原始与局部对比度归一化能量的四个分位数。特征标准差下限为 0.05，岭回归惩罚为训练例数的 0.1 倍，阈值取校准负例的第 95 百分位。模型文件内记录了原始参数包、训练脚本和冻结协议的 SHA-256。

在另行冻结的 20 张照片上，默认选择和单独拟合各通过 10 张，纹理保护通过 11 张。16 张模拟屏拍中，保护后通过 11 张；另 4 张暗光运动模糊在三种模式下均未通过。此前的 60 张属于开发对照。

## 按模糊原图的证据排序

`--rank-source-evidence` 对同一张原图生成的四个时刻候选排序。原图、四张细化候选和四张细化前的对应提案均使用已对齐的 512×512 图像，两组提案的时刻顺序一致。模型 JSON 包含 `scale` 和 `coefficients` 两个数组，各有 72 个有限数值，`scale` 中的元素为正数。Windows 原生工具计算局部有符号带通证据和交错像素块上的曝光回放证据。

```powershell
& $exe --rank-source-evidence .\rank-model.json .\source.png `
    .\candidate0.png .\candidate1.png .\candidate2.png .\candidate3.png `
    .\prior0.png .\prior1.png .\prior2.png .\prior3.png
```

输出 JSON 的 `scores` 与候选输入顺序相同，`order` 按分数从高到低给出从零开始的索引。分数用于同组排序。候选的回放核验及五官差异筛选在排序前单独完成。

## 公开样本回归

使用此前已生成的 DAEFR 测试样本三元组。在同一 `fixtures` 目录下建立 `1848`、`2762`、`739`、`1003` 和 `1432` 五个子目录，各放入 `source.png`、`codeformer.png` 和 `amd.png`。表中结果只对应当时的固定候选。验证脚本通过 Windows PowerShell 和 .NET System.Drawing 解码 PNG，并核对固定样本的 BGR 像素 SHA-256。

| 样本 | 默认展示 | 单独拟合 | 纹理保护 |
| --- | --- | --- | --- |
| 1848 | CodeFormer | AMD | CodeFormer |
| 2762 | CodeFormer、AMD | CodeFormer、AMD | CodeFormer、AMD |
| 739 | CodeFormer | CodeFormer | CodeFormer |
| 1003 | CodeFormer | AMD | CodeFormer |
| 1432 | CodeFormer | AMD | AMD |

```powershell
.\verify_public.ps1 -Executable $exe -Model .\hr-nosa-wflw-geometry.onnx -FixtureDirectory .\fixtures
```

验证脚本同时检查三种模式的选择、保护分数及阈值、观测与回放的灰度像素以及每张展示图与对应原候选的逐像素一致性。


## 把清晰候选的细节对齐到备选轮廓

```powershell
& $exe --transfer-guided-detail .\sharp-donor.png .\shape-guide.png .\transfer
```

两张图都使用同一糊图的 512×512 对齐坐标。双向光流在较小网格估计位移，检查往返一致性，将实际位移限制到 11 像素。输出 `warped.png` 为重采样后的底图。仅在两个候选的中频轮廓方向一致处校正对比度，所得图写为 `adjusted.png`。`transfer.json` 记录光流一致性、对比度支持和位移上限。可重复给出一组底图、轮廓图和输出路径。每组输出独立发布在运行目录下。

## 单部位曝光候选

```powershell
& $exe --bounded-exposure-directions .\learned-exposure.bin .\blurred.png `
    .\anchor-1.png .\anchor-2.png .\exposure-seeds .\directions
```

输入为同一糊图对齐坐标下的两个底图和两个四时刻候选组。时刻目录内的 `candidate-1.png` 至 `candidate-8.png` 依模型及位置 1、3、5、7 顺序排列。单图入口负责从原糊图生成这些中间图。 [单图入口](../portrait_codes/README.md#运行)

程序在新的结果目录写出四个拟合状态、八个局部方向的正负方案及 `directions.json`。回执记录权重、改动所在部位、时刻、相反符号方案以及按 2.2 伽马估计的最大回放差。整组回放明显降低且状态差异达到门槛时，回执才标记可进入展示筛选。

字典使用小端字节序。头为八个字节 `VADIR01\0` 及一个无符号 32 位样本数，当前版本为 168。每行依次是一个无符号 32 位拍摄组编号、四个部位各 63 个 float32 观测值、四个部位各 32×38 个按行排序的 float32 带符号差分。每份拍摄的六种时刻组合连续存放。已验证的本机文件为 `D:/Data/Build/visual-analysis-dev/portrait-learned-native-01/models/learned-exposure.bin`，SHA-256 为 `89a1abb1b8a0d5092463a03e0c5338d5dfa0830ed362fb43ded551a0386c6444`。

## 组合不同部位的曝光候选

`run_discrete.ps1` 从一张对齐的糊图生成全部中间图并保留回放。模型目录提供 `jin-240.onnx`、`signed-512.onnx`、`tail-2.onnx`、`hr-nosa-wflw-geometry.onnx` 及各模型引用的本地权重。运动先验文件包含四个 `caps_512` 值。按 [PortraitMoments 的运行说明](../portrait_moments/README.md#运行) 配置本机运行库。

```powershell
.\run_discrete.ps1 -InputPng .\blurred.png -OutputDirectory .\alternatives `
    -ModelDirectory .\models -MotionPrior .\motion-prior.json `
    -MomentsExecutable .\PortraitMoments.exe -CandidatesExecutable $exe
```

可通过 `-Device CPU` 指定时序模型在 CPU 上运行。程序输出组合回执路径。输出目录中的 `projection.log` 指向两对时刻的整数回放回执，`alternatives.log` 指向组合回执。组合保持每对短曝光的通道和，因此同一相机参数下可用该对原有的长曝光分量回放。

添加 `-PairedDetail` 可选择先联合重建每对曝光的有符号边缘。此时模型目录提供 `individual-edges.onnx`、`jin-240.onnx` 和 `hr-nosa-wflw-geometry.onnx`。程序分别组合高强度与常规强度的初始候选，每组输出各自的回放。使用 `-AllPairings` 可额外生成相邻时刻及交叉时刻各自的两组候选，使用同一组模型。

成对模式中的 `candidate-banks.json` 按组记录两种相对路径。`initial` 指向整数投影回执，可读取两对初始候选及对应回放。`combined` 指向部件组合回执，可读取该组的 16 张生成图。`pair-banks.json` 仍可用于直接读取各组的组合回执。标准输出给出原配对的高强度回执。 [成对模型输入说明](../portrait_moments/README.md#联合细化两张短曝光)

添加 `-ExpandDetailLevels` 可随常规候选一并输出原配对的中间强度 1.40 和更强的 2.55。可独立使用或与 `-AllPairings` 合用。`candidate-banks.json` 的 `middle` 和 `extra` 各提供一个 `initial` 回执，可读取四张候选及其成对回放。

添加 `-RightEyeDetail` 可随常规候选一并输出四张偏重画面右侧眼周的候选。该选项可独立使用，也可与 `-AllPairings` 和 `-ExpandDetailLevels` 合用。`candidate-banks.json` 中的 `right_eye_detail.initial` 指向四张候选和回放。

传入 `-QuantileModel .\raw-feature-quantiles.xml` 可随常规候选一并生成三组分位候选。将同名 `.bin` 放在 XML 旁。脚本从 `-ModelDirectory` 读取原配对和关键点模型。`candidate-banks.json` 中的 `quantile_eyes`、`quantile_compact_high` 和 `quantile_compact_middle` 各提供四张候选及其成对回放。该选项可独立使用或与其他成对选项合用。

已准备初始曝光候选和关键点时，可独立运行组合步骤。

```powershell
& $exe --discrete-exposures .\blurred.png .\shapes.json .\alternatives `
    .\seed0.png .\seed1.png .\seed2.png .\seed3.png
```

原图及四张初始曝光候选均为同一输入的 512×512 对齐裁切。形状文件的 `raw` 和 `first` 各包含 98 对坐标，分别来自原图和用于核对的候选。四个 `motion_caps` 值按图像左眼、右眼、鼻、嘴顺序给出，单位为像素，范围为大于 0 且不超过 32。程序计算双向光流，分别用固定位置和贴合原图关键点的窗口生成两组候选。

也可向同一命令传入固定窗四张、关键点窗四张，按各组时刻顺序排列。这种用法的形状文件只需提供 `raw` 和 `first`。两组的第 0、3 张以及第 1、2 张须各自具有相同的逐像素通道和。

程序用交错像素拟合曝光并在另一组像素复核。两组证据方向一致且超过阈值时，采用该区域支持的候选。其余区域按双眼、鼻、嘴形成四种组合，覆盖任意两组部位的全部二元选项。配对的像素和在整数舍入后仍保持。新的运行目录包含 16 张 PNG 和 `exposure-cover.json`，其中记录两组区域响应及各组合的权重。由糊图生成初始四时刻及关键点属于上游步骤。
