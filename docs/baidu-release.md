# 在 Windows 开发机配置百度网盘发布

仓库提供发布工具的安装和配置脚本。首次准备一台开发构建机时，运行以下命令，把 `Visual-Analysis` 换成团队约定的网盘发布目录名。安装脚本从百度下载固定版本的 Windows 安装器，核对 SHA-256，并安装 `bdpan 3.9.0`。

```powershell
.\scripts\setup_bdpan_release.ps1 -ReleaseDirectory Visual-Analysis -Authorize
```

已有 `bdpan 3.8.9` 或更高版本时，可以登记它的位置。已有百度授权时，用 `-ConfigPath` 指向本机的授权配置，省略 `-Authorize`。已有安装器可用 `-InstallerFile` 指定，同样会校验 SHA-256。

```powershell
.\scripts\setup_bdpan_release.ps1 -ReleaseDirectory Visual-Analysis -BdpanExecutable 'D:\Data\baidu-netdisk\bdpan.exe'
```

机器的发布配置保存在 `%LOCALAPPDATA%\VisualAnalysis\BaiduNetdisk\release-config.json`，这里记录 CLI、授权配置的路径和网盘目录名。`BAIDU_NETDISK_CREDENTIALS_FILE` 环境变量可指定另一份发布配置。百度账号通过设备码在每台需要上传的机器上分别授权。

开发机仍使用 `scripts/build_native.ps1` 构建、`scripts/test_native_operations.ps1` 验收、`scripts/publish_native.ps1` 打包和发布。要在同一台机器仅生成 ZIP 和 SHA-256 校验文件，运行发布脚本时传入 `-SkipBaiduUpload`。
