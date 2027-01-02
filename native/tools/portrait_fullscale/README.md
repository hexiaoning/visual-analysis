# 原尺寸单人照片实验

本工具仅用于本地离线研究。使用 PowerShell 7、MSVC x64、OpenCV 4.13 和 OpenVINO 2026.4 的 C++ SDK。模型目录需包含 scrfd_10g_bnkps.onnx 和 gfpgan-v1.4-fp32.onnx。指定 OpenCV build 目录和含 include、libs 的 OpenVINO 目录。请使用全新的输出目录。

```powershell
./build.ps1 $bin $ov $cv
$env:PATH = "$ov\libs;$cv\x64\vc16\bin;$env:PATH"
& "$bin\probe.exe" $models $output $photo
& "$bin\rank.exe" $output 1
```

probe 逐张独立处理参数中的图片，一张图只取检测分数最高的人脸，含多人时可能选错。每张保存对齐裁切及 0 至 3 四个候选，依次为直接、轻度平滑、中度平滑、轻度平滑后镜像。rank 读取这些文件，以输入裁切的轮廓 F1 排序。分数仅用于比较，不能据此确认身份。primary 标出最高分，alternative 只提示眼周有长边缘差异，可能是错误补画。所有候选都可能失真。仅测试了 CPU。

用仓库内本地三张照片按 01、02、03 顺序作为 probe 的三个图片参数后，可运行 `./verify.ps1 $bin $output`。这是同机回归检查，其他模型、硬件或库版本可能导致差异。模型和输入图片不随工具提交。
评测已有对齐图时使用 probe MODELS NEW_OUTPUT --aligned IMAGE ...。输入须为 512×512。最高轮廓分并列时 tied_for_best 标出全部并列者，primary 仅按输入顺序给出一个代表。用 test_tie.ps1 传入可执行目录及新的测试目录可检查平滑输入下的零分并列。

位置变化实验使用 probe MODELS NEW_OUTPUT --phase-aligned IMAGE ...，同样要求 512×512 对齐图。四个版本均先增强反差，再按左上、右下、左下、右上平移并在生成后复位。可用 test_phase.ps1 传入生成目录和样本数检查边界。rank 仍按原规则运行，不包含研究用的精确分块回放与差异选图。

单通道实验使用 probe MODELS NEW_OUTPUT --sensor-cpu IMAGE ... 或 --sensor-gpu。检测始终在 CPU，后者明确要求 OpenVINO GPU 执行生成。每图 0 至 3 对应调整反差后的彩色、蓝、绿、红视图，另存对应的 -guide.png。用 rank 对照未处理的对齐裁切。日志中 seconds 仅统计单次 restore，不包含模型编译。常规模式仍只使用 CPU。

## 局部生成实验

构建后执行 `probe.exe MODELS NEW_OUTPUT --context IMAGE ...`，每张照片单独检测对齐并保存 input、guide 和 0 到 4 五张输出。顺序为基础、弱眼强嘴、强眼弱嘴、同时强化、同时弱化。使用 `--context-color` 时，暗部强偏色的照片会尝试减弱中性反光，否则使用常规 guide。两个选项均使用 CPU，要求本地 GFPGAN 1.4 的调制张量名称和形状与 context.hpp 一致。原生工具只生成提案，评测报告的颜色回填和筛选由离线研究脚本完成。五官、眼镜和牙齿等细节可能失真。
