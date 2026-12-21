# 💻 CLI

## ✅ Acme

```bash
# 发起证书申请请求
$ acme.sh --issue -d '<DOMAIN>' --server letsencrypt --dns --yes-I-know-dns-manual-mode-enough-go-ahead-please

# 根据提示，前往域名中心添加相应的 TXT 记录值

# 使用 TXT 记录值，验证证书申请请求
$ acme.sh --issue -d '<DOMAIN>' --server letsencrypt --dns --yes-I-know-dns-manual-mode-enough-go-ahead-please --renew
```

## ✅ Docker

```bash
# 导入和导出镜像
$ docker save -o nginx.tar.gz docker.io/library/nginx:latest
$ docker load -i nginx.tar.gz

# 让容器之间可通过主机名互相访问
$ docker network ls
$ docker network create shared
$ docker run -it --rm --name app --network shared nginx

# 解决容器内无权访问宿主机目录的问题
$ docker run --rm -it --entrypoint /bin/bash authentik/server:2026.2
$ id # 假设输出的 uid:gid 为 636:636
$ chown 636:636 /data # 将宿主机目录 /data 的所有权修改为 636:636

# 拷贝镜像中某一文件至宿主机
$ docker create --name tmp nginx:latest
$ docker cp tmp:/etc/nginx/nginx.conf ./nginx.conf
$ docker rm tmp
$ docker container prune

# 自定义 `docker ps` 格式
$ docker ps --format "table {{.Image}}\t{{.Status}}\t{{.Ports}}\t{{.Names}}"
```

## ✅ Git

```bash
# 查看远程仓库
$ git remote -v

# 修改远程仓库地址
$ git remote set-url origin <URL>

# 设置全局用户名和邮箱
$ git config --global user.name '<USERNAME>'
$ git config --global user.email '<USEREMAIL>'

# 忽略 SSL 校验
$ git config --global http.sslVerify false

# gitblit 通过 ssh 拉取仓库时，需要开启 ssh-rsa
$ ssh-keygen -t rsa -b 4096
$ cat > ~/.ssh/config << 'EOF'
Host <HOST>
    HostKeyAlgorithms +ssh-rsa
    PubkeyAcceptedAlgorithms +ssh-rsa
EOF
```

## ✅ SQL

```bash
# 连接 postgresql 数据库
$ psql -h localhost -p 5432 -U <USERNAME> -d <DATABASE>
```

```sql
-- 单应用单数据库模式
CREATE USER app WITH PASSWORD '<PASSWORD>';
CREATE DATABASE app OWNER app;
```

## ✅ System

```bash
# 服务器免密登录
$ ssh-keygen # 客户端首次生成 SSH 密钥对
$ ssh-copy-id root@<HOST>
$ ssh root@<HOST>

# 查看当前目录下各文件夹的磁盘占用情况
$ du -h --max-depth=1

# 查看系统磁盘挂载情况
$ df -h
```

## ✅ Tailscale

```bash
# 将某一节点设置为出口节点
## 启用出口节点
$ tailscale set --advertise-exit-node=true
## 设置 IP 转发
$ echo 'net.ipv4.ip_forward = 1' | sudo tee -a /etc/sysctl.d/99-tailscale.conf
$ echo 'net.ipv6.conf.all.forwarding = 1' | sudo tee -a /etc/sysctl.d/99-tailscale.conf
$ sysctl -p /etc/sysctl.d/99-tailscale.conf

# 使用出口节点并允许访问本地网络
$ tailscale set --exit-node=<EXIT_NODE> --exit-node-allow-lan-access=true

# 开启 DNS 功能
# Magic DNS 依赖该设置
$ tailscale set --accept-dns=true
```
