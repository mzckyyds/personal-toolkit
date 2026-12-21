# 🍷 SillyTavern

## Sealos 部署

### 容器配置

- **镜像**: `ghcr.io/sillytavern/sillytavern:1.19.1`
- **挂载卷**: `/home/node/app/data/`
- **配置文件**: [/home/node/app/config/config.yaml](../config/sillytavern/config.yaml)

### 数据迁移

- **镜像**: `hermsi/alpine-sshd:latest`
- **环境变量**: `ROOT_PASSWORD=<ROOT_PASSWORD>`
- **挂载目录**: `/home/node/app/data/`
- **同步远程数据至本地**: `rsync -avzh --delete --info=progress2 --exclude=backups/ --exclude=thumbnails/ root@basex:/data/sillytavern-server/docker/data/<uuid>/ /tmp/<uuid>/`
- **同步本地数据至容器**: `rsync -avzh --delete --info=progress2 -e "ssh -p <port>" /tmp/<uuid>/ root@tcp.sealosbja.site:/home/node/app/data/default-user/`
