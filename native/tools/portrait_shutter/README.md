# 单帧直线运动实验

仅用于成像假设检验。输入为一张 512 × 512、三通道、8 位、未经再次压缩的无损图像。工具不访问网络、参考照片、身份图库或模型。实验工具独立于正式桌面程序。

## 构建与测试

使用 Windows x64、VS 2022 Build Tools、OpenCV 4.13.0 world。第二个参数是专用临时构建目录。运行示例使用 PowerShell。

```powershell
$opencv = 'D:\Data\Build\visual-analysis-dev\native\opencv\build'
$out = 'F:\Data\Build\shutter-test'
& .\native\tools\portrait_shutter\build.cmd $opencv $out
if ($LASTEXITCODE) { throw 'build or tests failed' }
$env:Path = "$opencv\x64\vc16\bin;$env:Path"
& "$out\portrait_shutter.exe" .\input.png .\new-result
```

输出目录必须尚不存在。每个可行运动参数产生一个候选和一张回放 PNG。motions.tsv 仅含表头表示无候选。peak_score 表示自相关的局部峰值强度，没有校准为概率。工具没有对多个运动参数作人脸去重，也不判断人像是否相同。

## 范围与原理

- 四个格点方向，奇数长度 3 到 41。每条射线以有效窗口内的像素均值曝光，逐通道四舍五入，边界处缩短并重新归一化。没有模拟缩放、相机噪声、屏幕网格或 JPEG。
- 方向二阶差分的负自相关峰用于提名参数。横向二阶差分均值低于 0.75 时放弃，减少对平滑插值的误判。启发式筛选可能漏掉真实运动。空结果不能证明不存在清晰原片。
- 沿运动方向求解正则化带状方程作为引导。水平和垂直运动按垂直于运动的方向进行 DCT 分频，斜向单独求解每条射线。
- 对长度 w 的窗口及观测码值 y，令 L = wy − floor(w/2)，要求 L ≤ S[r] − S[l] ≤ L + w − 1，其中 S 是通道前缀和。同时约束每个增量在 0 到 255。固定参数下将这些差分不等式写成带权有向图，负环表示不可行。
- 分别以引导前缀和与其负值初始化原图和反图的最短路，第二个结果取负。两个可行解的中点向下取整仍可行，因为每条边的界是整数。最终还会独立执行前向曝光并逐码验证。这里只给出一个可行点，不能保证最接近原图或覆盖其他外观。
- capture 和 project 也支持每边至多 2048 的小图。project 的 guide 是同尺寸的有限 CV_32FC3。测试独立枚举四像素小窗口的可行集合，并验证极短边界、非连续矩阵、四个方向和错误输入。
