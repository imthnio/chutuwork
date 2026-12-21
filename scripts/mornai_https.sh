#!/usr/bin/env bash
# Explicit opt-in for the MornAI Ubuntu ComfyUI container. No instance secrets in Git.
set -euo pipefail
host=${1:-}
port=${2:-}
if [[ ! "$host" =~ ^[a-zA-Z0-9][a-zA-Z0-9.-]{1,250}$ || ! "$port" =~ ^[1-9][0-9]{0,4}$ ]] || ((port>65535)); then
  echo "请传入控制台显示的公网主机名及 8001 对应的公网端口" >&2
  exit 2
fi
dir=/opt/krea-gateway
cfg=/etc/supervisor/conf.d/mornai-service-comfyui.conf
gateway=/etc/supervisor/conf.d/krea-gateway.conf
src=/.mornai/tools/pkg/comfyui/comfyui.sh
render_config() {
  local origin
  origin=$(printf '%s' "$host" | sed 's/[.]/[.]/g')
  # Browsers omit the default port from HTTPS origins.
  if [[ "$port" == 443 ]]; then
    origin+="(:443)?"
  else
    origin+=":$port"
  fi
  sed -e "s/@HOST@/$host/g" -e "s/@ORIGIN@/$origin/g" <<'NGINX'
load_module /opt/krea-gateway/ngx_stream_module.so;
worker_processes 2;
user www-data;
pid /run/krea-gateway.pid;
error_log stderr warn;
events { worker_connections 1024; }
stream {
    map $ssl_preread_protocol $target {
        "" 127.0.0.1:8188;
        default 127.0.0.1:16443;
    }
    server {
        listen 8001;
        ssl_preread on;
        proxy_pass $target;
        proxy_timeout 1h;
        proxy_connect_timeout 5s;
    }
}
http {
    access_log off;
    server_tokens off;
    client_body_temp_path /opt/krea-gateway/tmp/body;
    proxy_temp_path /opt/krea-gateway/tmp/proxy;
    fastcgi_temp_path /opt/krea-gateway/tmp/fastcgi;
    uwsgi_temp_path /opt/krea-gateway/tmp/uwsgi;
    scgi_temp_path /opt/krea-gateway/tmp/scgi;
    server {
        listen 127.0.0.1:16443 ssl;
        server_name @HOST@;
        ssl_certificate /opt/krea-gateway/server.pem;
        ssl_certificate_key /opt/krea-gateway/key.pem;
        ssl_protocols TLSv1.2 TLSv1.3;
        auth_basic "出图工作台";
        auth_basic_user_file /opt/krea-gateway/htpasswd;
        client_max_body_size 2100m;
        add_header X-Frame-Options DENY always;
        add_header Referrer-Policy no-referrer always;
        add_header X-Content-Type-Options nosniff always;
        location / {
            if ($http_origin !~* "^$|^https://@ORIGIN@$") { return 403; }
            proxy_pass http://127.0.0.1:6006;
            proxy_http_version 1.1;
            proxy_set_header Authorization "";
            proxy_set_header Cookie "";
            proxy_set_header Host $http_host;
            proxy_set_header X-Forwarded-Proto https;
            proxy_request_buffering off;
            proxy_buffering off;
            proxy_read_timeout 1800s;
            proxy_send_timeout 1800s;
        }
    }
}
NGINX
}

if [[ "${3:-}" == --preview ]]; then render_config; exit 0; fi
if [[ "${3:-}" != --enable || ! -f "$src" || ! -f "$cfg" || $EUID -ne 0 ]]; then
  echo "仅支持晨涧云原版 ComfyUI 容器。确认没有出图任务后加 --enable 将短暂重启 ComfyUI。" >&2
  exit 2
fi
[[ ! -e "$dir" && ! -L "$dir" && ! -e "$gateway" && ! -L "$gateway" ]] || {
  echo "保留已存在的网关配置，未更改。" >&2; exit 1;
}
grep -Fq "command=$src" "$cfg"
grep -q -- '--listen 0.0.0.0 --port 8001' "$src"
[[ -s /root/ComfyUI/login/PASSWORD ]] || { echo "请先为原 ComfyUI 设置密码"; exit 1; }
listeners=$(ss -Hltn)
grep -Eq '127[.]0[.]0[.]1:6006[[:space:]]' <<< "$listeners"
if grep -Eq ':(8188|16443)[[:space:]]' <<< "$listeners"; then echo "网关端口冲突"; exit 1; fi
curl -fsS --max-time 10 --noproxy '*' http://127.0.0.1:6006/api/gem/status >/dev/null
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
cd "$work"
apt-get update -qq
apt-get download nginx-core libnginx-mod-stream
for pkg in ./*.deb; do dpkg-deb -x "$pkg" root; done
install -d -m 755 "$dir" /var/log/nginx
install -d -o www-data -m 700 "$dir/tmp"
install -m 755 root/usr/sbin/nginx "$dir/"
install -m 644 root/usr/lib/nginx/modules/ngx_stream_module.so "$dir/"
cd "$dir"
cp -p "$cfg" comfyui.conf.bak
sed -e 's#^ENV_FILE=.*#ENV_FILE="/.mornai/tools/pkg/comfyui/comfyui_env.sh"#' \
    -e 's/--listen 0.0.0.0 --port 8001/--listen 127.0.0.1 --port 8188/' "$src" > comfyui.sh
bash -n comfyui.sh
chmod 755 comfyui.sh
render_config > gateway.conf
umask 077
san="DNS:$host"
if [[ "$host" =~ ^[0-9]+(\.[0-9]+){3}$ ]]; then san="IP:$host"; fi
openssl req -x509 -newkey ec -pkeyopt ec_paramgen_curve:prime256v1 -sha256 -nodes -days 90 \
  -keyout key.pem -out server.pem -subj "/CN=$host" -addext "subjectAltName=$san" \
  -addext 'basicConstraints=critical,CA:FALSE' -addext 'extendedKeyUsage=serverAuth'
./nginx -t -c "$dir/gateway.conf"
openssl rand -hex 18 > studio-password
{ printf 'studio:'; openssl passwd -6 -stdin < studio-password; } > htpasswd
chgrp www-data htpasswd
chmod 640 htpasswd
rollback() {
  trap - ERR
  if [[ -f "$gateway" ]]; then mv "$gateway" "$dir/disabled.conf"; fi
  cp -p "$dir/comfyui.conf.bak" "$cfg"
  supervisorctl reread || true
  supervisorctl update krea-gateway || true
  supervisorctl update comfyui || true
  echo "已尝试恢复原配置，请用 supervisorctl status 检查服务。" >&2
  exit 1
}
trap rollback ERR
sed -i "s|^command=$src|command=$dir/comfyui.sh|" "$cfg"
cat > "$gateway" <<'EOF'
[program:krea-gateway]
command=/opt/krea-gateway/nginx -c /opt/krea-gateway/gateway.conf -g "daemon off;"
autostart=true
autorestart=true
stopsignal=QUIT
redirect_stderr=true
stdout_logfile=/var/log/nginx/krea-gateway.log
stdout_logfile_maxbytes=5MB
stdout_logfile_backups=2
EOF
supervisorctl reread
supervisorctl update comfyui
supervisorctl update krea-gateway
sleep 3
status=$(curl --max-time 10 --noproxy '*' --cacert server.pem --connect-to "$host:$port:127.0.0.1:8001" -sS -o /dev/null -w '%{http_code}' "https://$host:$port/")
[[ "$status" == 401 ]]
trap - ERR
echo "工作台 https://$host:$port/#anima  账号 studio"
echo "请通过 SSH 查看独立随机密码 sudo cat $dir/studio-password"
echo "仅在核对证书指纹一致后登录。"
openssl x509 -in server.pem -noout -fingerprint -sha256
