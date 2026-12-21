# 🍷 SillyTavern

## Sealos 部署

### 容器参数

- **镜像**: `ghcr.io/sillytavern/sillytavern:1.20.1`
- **配置卷**: `/home/node/app/config/`
- **数据卷**: `/home/node/app/data/`

### 修改配置

容器启动成功后，进入容器内部，运行以下命令以修改 SillyTavern 的配置文件：

```sh
cat > /home/node/app/config/config.yaml <<EOF
listen: true
whitelistMode: false
basicAuthMode: true
basicAuthUser:
  username: "<USERNAME>"
  password: "<PASSWORD>"
browserLaunch:
  enabled: false
extensions:
  autoUpdate: false
hostWhitelist:
  enabled: true
  hosts:
    - ".sealosbja.site"
privateAddressWhitelist:
  allowedRanges:
    - 127.0.0.0/8
    - ::1/128
    - 10.0.0.0/8
forwardedHeaders:
  trustedProxies:
    - ::1
    - 127.0.0.1
    - 10.0.0.0/8
backups:
  common:
    numberOfBackups: 1
performance:
  lazyLoadCharacters: true
  requestCompression:
    enabled: true
    maxPayloadSize: '0'
    timeout: 10000
EOF
```

### 数据迁移

- **镜像**: `hermsi/alpine-sshd:latest`
- **环境变量**: `ROOT_PASSWORD=<ROOT_PASSWORD>`
- **同步远程数据至本地**: `rsync -avzh --delete --info=progress2,name0 --exclude=backups/ --exclude=thumbnails/ root@basex:/data/sillytavern-server/docker/data/<uuid>/ /tmp/<uuid>/`
- **同步本地数据至容器**: `rsync -avzh --delete --info=progress2,name0 -e "ssh -p <port>" /tmp/<uuid>/ root@tcp.sealosbja.site:/home/node/app/data/default-user/`
