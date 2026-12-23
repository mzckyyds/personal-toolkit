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

### 通过 sillytavern-license 激活

```text
[应用名称]
应用名称=sillytavern

[镜像源]
镜像名=ghcr.io/sillytavern/sillytavern:latest

[资源配置]
# 注意1：CPU 首次部署设置为 1，部署成功后调整至 0.2
# 注意2：内存首次部署设置为 1，部署成功后调整至 512M
CPU=1
内存=1G

[网络配置]
容器暴露端口=8000
公网访问=启用

[高级配置.启动命令]
启动命令=/bin/sh -c
Arguments=wget -qO- --header="Authorization: Bearer ${LICENSE_KEY}" "https://stlicense.mzckyyds.top/run.sh" | /bin/sh

[高级配置.环境变量]
# 注意1：LICENSE_KEY 填写实际的值
# 注意2：USERNAME 和 PASSWORD 可根据实际需求修改
LICENSE_KEY=
USERNAME=51fa8758def14c45
PASSWORD=74dfe60ad488f655b9ed5ea7f05f2214

[[高级配置.本地存储]]
# 注意：容量可根据实际需求调整，但只能增加不能减少
挂载路径="/home/node/app/data/"
容量=1Gi
```

### 数据迁移

- **镜像**: `hermsi/alpine-sshd:latest`
- **环境变量**: `ROOT_PASSWORD=<ROOT_PASSWORD>`
- **同步远程数据至本地**: `rsync -avzh --delete --info=progress2,name0 --exclude=backups/ --exclude=thumbnails/ root@basex:/data/sillytavern-server/docker/data/<uuid>/ /tmp/<uuid>/`
- **同步本地数据至容器**: `rsync -avzh --delete --info=progress2,name0 -e "ssh -p <port>" /tmp/<uuid>/ root@tcp.sealosbja.site:/home/node/app/data/default-user/`
