# 屏拍人像底图选择

这个 Windows 11 x64 离线研究工具同时输入原生屏拍像素、同一人脸的 512×512 原始裁切及既有首选。它先在原生像素上定位重复屏纹，再沿实测周期取样。它比较两张底图在已测屏纹频带和五官中频的幅度，并核对相对原图的低频偏差。最后保留一张。

## 构建

使用主应用采用的 MSVC x64、Windows SDK、OpenCV 4.13.0 的 Windows world 版及 nlohmann/json 3.12.0 单头文件。构建脚本将 EXE 和 OpenCV 运行库写入指定目录。运行时用 OpenCV 处理本地文件指定的图像。

```powershell
.\build.ps1 -OutputDirectory "$env:TEMP\portrait-screen" `
    -MsvcDirectory $env:MSVC_TOOLS -WindowsSdkDirectory $env:WINDOWS_SDK `
    -OpenCvDirectory $env:OPENCV_BUILD -JsonIncludeDirectory $env:JSON_HEADERS
```

## 执行

每行图像路径以 UTF-8 写在 `rows` 对象内。以下示例中，`native` 是保留拍摄像素的源图，`alignedRaw` 是同一张图按仿射矩阵得到的脸区，`previous` 是同一脸区的既有首选图。`nativeToAligned` 中的坐标为先 x 后 y。矩阵与原始裁切必须来自同一次人脸对齐。

```json
{
  "rows": {
    "example": {
      "native": "D:/cases/native.png",
      "alignedRaw": "D:/cases/raw-face.png",
      "previous": "D:/cases/previous.png",
      "nativeToAligned": [[2, 0, 0], [0, 2, 0]],
      "transport": {"mode": "direct"}
    }
  }
}
```

如原生输入是完整拍摄图的一块，可用 `delta`，在 `transport.matrix` 提供这块裁切到 512 网格的矩阵，去纹改变量在边缘渐弱后贴回原始裁切。已缩小解码的参考组用 `reduced`，在 `transport` 内另提供 `withinSource`、`full`、`reduced`、`resized` 和 `matrix`，让校正量依次沿完整采集坐标、缩小解码尺寸、面积重采样尺寸和最终对齐变换贴回。尺寸按宽、高给出。

```powershell
$exe = "$env:TEMP\portrait-screen\PortraitScreen.exe"
& $exe D:\cases\manifest.json D:\cases\screen-run-01
```

请为每次执行指定新的输出目录。每个样例保存周期去纹图 `phase.png` 和选中的 `selected.png`，成功处理完全部样例后才写入 `results.json`。其中记录选路、频峰、三类判断量及耗时。屏纹频带的下降可能伴随其他可见色带残留，选择结果仍需用有清晰参考的配对验收。

需要比较去屏纹后再去运动模糊时，可在清单的 `rows` 同级设置 `"writeNarrow": true`。每个样例会额外保存 `narrow.png` 并记录 `subtractMs`。该分支在线性 RGB 像素中估计实测频峰附近的本地正弦和余弦幅度，按相位一致性减少重复纹理。若下游模型需保留拍摄像素尺度，可使用 512×512 原生区域，将该区域同时填作 `native`、`alignedRaw` 和 `previous`，并使用单位矩阵及 `direct` 传递。该对照不参与 `selected.png` 的选择。

设置 `"writeFineCorrection": true` 可额外保存 `fine-correction.png`。用标准差为 2.2 像素的高斯滤波取得对齐原图与周期平均图的低频亮度差，将同一个亮度差加到周期平均图的三个颜色通道。这样保留较宽尺度的原图亮度和周期平均图的色差。`fineCorrectionMs` 和 `fineCorrectionDevice` 分别记录此步耗时和实际设备。兼容的 OpenCL GPU 可加速此步，CPU 提供回退。它是一张额外的评测候选，部分成图仍可见屏纹。[屏拍配对验证](../../../docs/portrait-native-paired-evaluation.md#用局部相干性检验屏纹的谐波和交叉频率)

设置 `"writeScaleCorrection": true` 可额外保存 `scale-mild.png`、`scale-moderate.png` 与 `scale-broad.png`。工具从同一糊图计算亮度保留底图，再以 1.2、3.4 和 9 像素的高斯尺度分开处理细节及较宽的五官轮廓。中等与宽带档受脸区软窗和灰阶改变量上限约束。轻度档用 75% 亮度保留底图和 25% 中等档相加。这些图是同一外观的不同处理强度，供离线评测。`scaleCorrectionMs` 和 `scaleCorrectionDevice` 记录耗时和实际设备。兼容的 OpenCL GPU 优先，CPU 提供回退。`writeFineCorrection` 可独立控制是否另存亮度保留底图。[初始配对验证](../../../docs/portrait-native-paired-evaluation.md#独立屏拍的亮度轮廓诊断和单图修正) · [轻度档复核](../../../docs/portrait-native-paired-evaluation.md#比较单图回贴轮次和较低幅度)

## 用糊图校正生成候选的五官细节

```powershell
& $exe --project-screen-contours D:\cases\contour-manifest.json D:\cases\contour-run-01
```

清单的 `rows` 为样例名到输入对象的映射。每个对象提供 `observed`、`guide` 和 `donor`，分别是糊图裁切、同源亮度引导图和同源模型候选，三者使用相同的 512×512 对齐坐标。工具按原图轮廓的支持程度合成 `guided.png`。再用五官外围的两个交错区域分别拟合模糊、平移和亮度，回贴两折方向一致的残差，得到 `projected.png`。拟合数据不足时保留引导成图。回执的 `cameras` 记录两折的标准差、横向及纵向偏移，单位为 192 像素裁切上的像素。`projectionMs` 记录本地投影的处理耗时。[配对评测](../../../docs/portrait-native-paired-evaluation.md#以屏拍回放约束整脸生成候选)

在 `rows` 同级设置 `"writeProjectionSteps": true`，可在有两折拟合结果的样例目录中另存 `projected-step-1.png` 和 `projected-step-2.png`。末轮校正仍写入 `projected.png`。[轮次配对复核](../../../docs/portrait-native-paired-evaluation.md#比较单图回贴轮次和较低幅度)

## 量化四处五官的边缘一致性

```powershell
& $exe --score-screen-contours D:\cases\contour-score-manifest.json D:\cases\contour-score-run
```

清单的 `rows` 将每个样例名映射到 `guide` 和 `candidates`。前者为同一糊图派生的亮度保留图，后者为候选名到图片路径的映射。所有输入使用同坐标的 512×512 BGR 裁切。命令分别计算 σ 为 1.42、3.1、6.8 像素的相邻高斯亮度差，比较两档带通的有符号相关。每张候选的 `parts` 按画面从左到右的双眼、鼻、嘴给出四个值，`weakest` 是其最小值。负值表示主要边缘方向不一致，低纹理部分的分数趋近零。`results.json` 保存分数和耗时，供候选筛选评测。[真原片及形变对照](../../../docs/portrait-native-paired-evaluation.md#复核回放门槛并校准局部轮廓)

## 增强有原图支持的边缘

```powershell
& $exe --boost-observed-edges D:\cases\edge-boost-manifest.json D:\cases\edge-boost-run
```

清单的 `rows` 将样例名映射到 `guide`、`candidate` 和可选的 `strength`。图像使用同坐标的 512×512 BGR 裁切。`guide` 是同一糊图派生的亮度保留图。`strength` 默认 0.45，范围为 0–0.72。命令按两张图在局部带通上的方向一致程度增强候选边缘，输出 `<样例名>-boosted.png`。脸区以外保留原像素。回执记录强度、耗时和设备。OpenCL GPU 优先，设置同级 `"preferOpenCl": false` 可显式使用 CPU。[配对验证](../../../docs/portrait-native-paired-evaluation.md#区分屏纹与清晰细节)

每个样例可用 `partMask` 限定增强部位。画面左眼、右眼、鼻、嘴分别为 1、2、4、8，相加表示组合。例如 `6` 处理画面右眼及鼻。`0` 输出原候选，省略该字段使用整脸增强。工具以软窗过渡，回执会记录生成时使用的掩码。[局部候选评测](../../../docs/portrait-native-paired-evaluation.md#验证局部形状与细节候选)

## 补偿屏摄反光造成的灰雾

```powershell
& $exe --correct-screen-veil D:\cases\veil-manifest.json D:\cases\veil-run
```

清单的 `rows` 将每个样例名映射到一张对齐的 512×512 BGR `candidate`，可选填 `strength` 和 `neutral`。命令用脸外暗部图块估计平滑的反光场，再在线性光域补偿脸区。强度默认 0.82，取值 0–1，零强度直接输出候选。默认 `neutral: true`，设为 `false` 时分别使用三个颜色通道的估计。每个样例保存 `<样例名>-veil.png`，回执记录补偿强度、脸区中心的线性 BGR 估计、耗时和设备。清单同级可设置 `"preferOpenCl": true` 启用兼容 GPU，失败时回退 CPU。

将补偿图作为 `--boost-observed-edges` 的 `candidate`，保持同源 `guide`，历次原拍摄回放可以复用同一仿射坐标。[人像配对结果](../../../docs/portrait-native-paired-evaluation.md#核对人像范围并复测屏摄漏例)

## 复核同一外观的反光补偿候选

```powershell
& $exe --refine-veil-representative D:\cases\refine-veil.json D:\cases\refine-veil-run
```

清单的 `rows` 提供原拍摄图 `native`、原坐标到对齐脸区的 `nativeToAligned`、同源亮度引导图 `guide` 和现有首图 `previous`。引导图和首图均为 512×512，可为裁切的原拍摄图提供 `nativeCropOrigin`。

命令共享一次反光场拟合，分别运行中性与两档分通道补偿，沿用同源引导进行两轮边缘增强。如果某个五官的原网格回放误差明显升高，就从原候选取回该处高频结构，再复测。只有中性和分通道路线在同一部位修复后都满足回放门槛，才输出更清晰的版本。每个样例写出一个 `<样例名>-representative.png`。回执的 `replacement` 为 `null` 时，输出保留原图像素。发生替换时记录补偿路线、修复部位及相对回放和细节分数。部位按画面左眼、右眼、鼻、嘴给出 0–3。此命令默认使用 CPU，同级设置 `"preferOpenCl": true` 可用兼容的 OpenCL GPU 做边缘增强。[原生出图与配对评测](../../../docs/portrait-native-paired-evaluation.md#复核反光补偿后同一外观的展示)

## 按拍摄像素重排已有候选

清单设置 `"rankAtCaptureResolution": true` 时，每个样例提供原生拍摄图、原生图到对齐脸区的仿射矩阵，以及该脸区的 512×512 候选。用 `previous` 给出目前展示的一个或两个候选名称。

如果 `native` 是从完整拍摄图裁出的原生像素，而 `nativeToAligned` 从完整拍摄图坐标映射到对齐脸区，请同时填入 `"nativeCropOrigin": [x, y]`。两项均为裁切左上角在完整拍摄图中的非负整数坐标。工具会先加上该偏移，再应用仿射矩阵。对完整拍摄图或已有裁切局部矩阵的清单，省略该字段。

```json
{
  "rankAtCaptureResolution": true,
  "rows": {
    "example": {
      "native": "D:/cases/screen.png",
      "nativeToAligned": [[2, 0, 0], [0, 2, 0]],
      "previous": ["primary"],
      "candidates": {
        "primary": "D:/cases/previous.png",
        "demoire": "D:/cases/demoire.png"
      }
    }
  }
}
```

工具把候选回放到拍摄像素网格，用五官之外的像素拟合亮度和首图的模糊程度，再比较眼、鼻、嘴的残差。原先展示一张时，误差下降超过 2% 且脸区带通幅度相对首图为 0.60–1.40 的备选可参与替换。单张输出写入 `selected.png`，既有双候选按原顺序写入 `selected.png` 和 `selected-2.png`。`results.json` 记录入选名称、模糊尺度及全部候选的误差和细节幅度比。该结果用于屏摄配对评测。

清单顶层可设置 `"reportFeatureReplay": true`。每个候选的 `featureErrors` 按对齐图上从左到右的双眼、鼻、嘴顺序记录四项误差。拍摄图中观测不足的部位记为 `null`。`error` 是可观测各项的平均值。

在清单同级设置 `"guardCaptureDetail": true` 可试用按屏纹强度放宽上限的规则。工具在拍摄像素上测量五官之外脸区的 Lab 色度带通均方根，写入 `chromaBandRms`，有效像素不足时该值为 `null`。色度低于 2.0 且未检出方形网格时，误差比原首图下降超过 20% 的候选可超过 1.40 倍细节上限。若另一张的误差降幅也超过 20%、回放误差至多比当前入选图高 10%、细节幅度至少再高 20%，则优先显示它。

`squareCarrier` 表示检测到方形网格并启用原细节上限。检测使用拍摄网格上的重复频峰，两支频率的模长相差至多 8%，夹角余弦的绝对值至多 0.12。这个判断也适用于灰度网格。单向条纹、长方网格和明显透视变形仍需其他检测方法。

启用 `guardCaptureDetail` 时，可在单个样例设置 `"contourAlternative": "sadt-direct"`，指定 `candidates` 中的一个备选。工具先按原规则选图，再把备选回放到同一拍摄网格，比较眼、鼻、嘴的带通相关和五官之外的高频幅度。每个足量部位的相关须至少为 0.86，且至多比已选图低 0.03。色度小于 2.0、回放误差至多为 0.28 时，备选还需使高频幅度至少下降 2%。平均轮廓相关的允许损失取 0.018 与 `0.006 + 0.12 × 高频下降比例` 的较小值。另一种替换须同时有至少 40% 的回放误差下降、0.012 的平均轮廓相关提升，以及不超过拍摄图 96% 的高频幅度。检测到方形网格或已经选了两张时，轮廓比较无需执行。

设定 `contourAlternative` 的样例会记录 `contourAlternativeUsed`，表示是否由轮廓比较替换首图。评测使用 SADT 直出作为指定候选。

同设 `rankAtCaptureResolution`、`guardCaptureDetail` 和 `balanceCaptureDetail` 为 `true`，可给触发方形网格保护且原先只展示首图的样例尝试有限的细节修正。备选须比首图少至少 8% 的回放误差，细节幅度比须大于 1.40 且不超过 1.85。修正前后在可测的两相分量上残留屏纹都须在拍摄图的 30% 以内。先扣除同相屏纹，再有限衰减高频，眼、鼻、嘴的衰减较弱，目标细节比不高于 1.385。生成的备选按原回放规则参与比较。`detailBalanced` 记录每张新增候选及其文件名，候选图和最后的 `selected.png` 均写在样例目录。

## 测试候选的有界细节修正

```powershell
& $exe --project-capture-detail D:\cases\detail-bound-manifest.json D:\cases\detail-bound-run
```

清单的 `rows` 将样例名映射到 `anchor` 和 `candidate`。两者是同一糊图派生的 512×512 底图和待检查候选。若候选的亮度带通幅度超过底图的 1.385 倍，命令尝试两条调整方向。`background` 减少脸区高频，对双眼、鼻和嘴减弱衰减，脸窗外保持原候选像素。`linear` 向底图混合。每条路线用带通能量的二次式估计交点，再以量化后的图片验证上限。

`results.json` 记录原幅度比 `originalDetailRatio`、设备 `device`、用时 `projectionMs` 和生成图的 `image`、`strength`、`detailRatio`。已经在目标幅度内或给定方向无法达到上限时，该项为 `null`。生成图可用同一拍摄像素回放清单重新评分。[配对和回放评测](../../../docs/portrait-native-paired-evaluation.md#限制局部高频后复核拍摄回放)

## 检查已有首图是否整体偏暗

`--capture-tone-guard` 用 512×512 原始对齐脸区检查已有首图的曝光。它将脸区分为两组交错图块，剔除过曝和过暗区域，要求每组的首图中位亮度至少低 21 档，再考虑替换。备选须在两组均明显减小低频亮度误差，同时保留首图眼、鼻、嘴的轮廓约束。工具还会比较同一首图经有界、局部明暗校正后的版本。

```json
{
  "rows": {
    "example": {
      "observed": "D:/cases/raw-face.png",
      "previous": ["primary"],
      "candidates": {
        "primary": "D:/cases/previous.png",
        "demoire": "D:/cases/demoire.png"
      }
    }
  }
}
```

```powershell
& $exe --capture-tone-guard D:\cases\tone-manifest.json D:\cases\tone-run-01
```

`previous` 的第一项为待检查首图，其他已选项跳过替换比较。备选按清单顺序比较，同分时保留较早遇到的备选。`gap` 可设在 `rows` 同级，以 8 位灰度档为单位，默认 21。每个样例保存 `selected-<样例名>.png`，`results.json` 记录所选名称，其中 `tone-only` 表示首图的明暗校正版本。这条规则用于比较同一脸区的候选与原拍摄图的明暗和轮廓一致性。

## 合并换方向去屏纹的推理结果

```powershell
& $exe --grid-fusion D:\cases\grid-manifest.json D:\cases\grid-run-01
```

清单的 `rows` 对象按样例名记录 `observed`、`color` 和 `frames`。前两项是 512×512 对齐的原始脸区和已校色脸区。第三项包含八个方向的推理输入记录。每项用 `tensor.path` 给出模型输入张量路径，例如 `D:/cases/0.f32`。工具读取同目录中的 `0-fhdmi.f32` 和 `0-uhdm.f32`，格式为 512×512、RGB 分平面、小端单精度。每项还给出 `pose`，例如 `[1, true]` 表示输入时先左右翻转，再逆时针旋转 90 度。给出 2×3 的 `to_grid`，将撤销旋转和翻转后的窗口重采样到 512×512 对齐脸区。

每个 `case-<样例名>` 目录保存多频带融合图、细节增强图及两种校色结果。分别用 `bandmix.png`、`bandmix-detail.png`、`color-mix.png` 和 `color-tone-mix.png` 表示。后一种校色同时使用供体的宽尺度亮度。`results.json` 记录完成的样例数。此命令在 CPU 执行对齐、融合和校色，输入为已生成的推理张量。

## 对齐三个模型视图再取中值

```powershell
& $exe --align-model-views D:\cases\view-alignment.json D:\cases\view-run-01
```

`rows` 中每个样例提供 `observed` 原始脸区、`anchor` 稳定底图和 `views` 三个模型输出路径。所有输入是同一脸区的 512×512 彩色图，已恢复到同一方向。在半分辨率上用两个频带比较四个五官外围分区。使用当前原图与底图共同支持的整脸位移，回到 512 像素网格时每轴最多 3 像素。

每个样例目录保存原三图中值 `median.png`、整脸平移中值 `warp-whole.png` 及逐图对齐后的中值 `align-then-median.png`。`results.json` 的 `whole` 和 `views` 记录应用的采样位移。值为 `null` 对应沿用原坐标。该命令只读取本地图像并在 CPU 执行。

## 在去纹底图上融合生成图的亮度细节

```powershell
& $exe --mix-generated-detail D:\cases\detail-mix.json D:\cases\detail-mix-run-01
```

`rows` 中每个样例提供 `anchor` 和 `generated`，分别指向 512×512 的去纹底图与同一坐标下的生成图。两图都应使用彩色像素。工具取两张图相对 σ 为 4 像素高斯低通的亮度差，在椭圆脸区按固定比例 0.40 和软边权重混入底图，单通道改变量限制在约 19 个 8 位灰阶。

每个样例保存 `mixed-<样例名>.png`，`results.json` 记录对应文件名。命令在 CPU 上执行，结果可追加到同一案例的拍摄像素回放清单进行评测。

清单顶层可设置 `"method": "band-transfer"`。此时 `anchor` 为已有首图，`generated` 为已对齐的去纹细节供体。工具使用原生 OpenCV DFT，从供体回贴四个亮度带通并按固定比例增强细节。校正限制在椭圆脸区和归一化亮度 ±0.13 内，保留底图的低频外观。该模式生成一张候选供配对评测。省略 `method` 时沿用前述生成图融合。

设置 `"method": "coherent-contours"` 时，从同一张糊图派生的底图和生成图分别填入 `anchor`、`generated`。可选的 `observed` 指定同坐标、保留原轮廓的亮度引导图，省略时用底图。四个亮度频带分别调整供体对比度，同方向的观测轮廓允许较大回贴量。色差沿用底图，局部改变量受限，脸窗外逐像素保持。每个样例的 `results.json` 项包含成图文件名 `image`、`device` 和 `transferMs`。兼容 OpenCL 的 GPU 执行带通校正累加，失败时回退到 CPU。该命令生成可与现有候选一起评测的图。[实拍配对复核](../../../docs/portrait-native-paired-evaluation.md#以同源生成图补充整脸轮廓)

## 仅用原始裁切的细节处理

运行 `PortraitScreen.exe --observed-detail input.json 新输出目录`。每个样本只读一张对齐后的 512×512 BGR 图，无需参考人像、生成候选、模型或网络。

```json
{"rows":{"portrait":{"alignedRaw":"F:/input/face.png"}},"preferOpenCl":false}
```

每张图输出一张 PNG。`results.json` 中的 `route` 表示根据面部中心各尺度的对比度选择的处理方式。`focus` 保留平滑基底并加强中频，`carrier` 抑制周期纹理并限制细节放大，`regular` 按方向和局部噪声控制细节增益。参数在配对图上调过，这个步骤无法确认原图中缺失的五官。

`computeMs` 只计处理时间。`scaleDevice` 记录六尺度滤波实际使用的设备。只有 `regular` 有这个可选 OpenCL 路径。显式设置 `preferOpenCl` 为 true 可尝试 GPU，设备不支持或执行失败时使用 CPU。本机 UHD 630 未测得提速，默认关闭。

用 `test_observed_detail.ps1 -Executable <工具路径> -Directory <新测试目录>` 生成三张合成测试图，复核平坦区域、条纹抑制和对比度。
