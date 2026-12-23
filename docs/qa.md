# 💡 QA

## ✅ 如何解决 sealos 中以非 root 运行容器时，对文件或文件夹无操作权限的问题

1. 以 `/bin/sh -c tail -f /dev/null` 命令启动，然后进入容器内输入 `id` 查看用户及用户组信息（假设结果显示为 uid=1000, gid=0）。
2. 然后在 **KubePanel > Deployments/Stateful Sets** 找到对应项，点击 **Update**。
3. 找到 **securityContext**，应用如下配置：`runAsUser: 1000`、`runAsGroup: 1000` 和 `fsGroup: 0`。

## ✅ 如何在 sealos 中迁移数据

以下以 SillyTavern 为例，演示如何在 sealos 中迁移数据：

- **镜像**: `hermsi/alpine-sshd:latest`
- **环境变量**: `ROOT_PASSWORD=<ROOT_PASSWORD>`
- **同步远程数据至本地**: `rsync -avzh --delete --info=progress2,name0 --exclude=backups/ --exclude=thumbnails/ root@basex:/data/sillytavern-server/docker/data/<uuid>/ /tmp/<uuid>/`
- **同步本地数据至容器**: `rsync -avzh --delete --info=progress2,name0 -e "ssh -p <port>" /tmp/<uuid>/ root@tcp.sealosbja.site:/home/node/app/data/default-user/`

## ✅ Pi Agent 使用 pi-antigravity 插件时如何跳过审批

```
/antigravity.acp mode auto
/antigravity.acp auto-approve on
```
