# Running the server as a service

1. Put the project in `/srv/local-llm`, or change the paths in `local-llm-xpu.service`.
2. Set `User=` to an account in the `render` and `video` groups.
3. Install and start it:

```bash
sudo cp local-llm-xpu.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now local-llm-xpu
```

The server only accepts connections from the same computer. To open it to your whole network, put `0.0.0.0` in
`server/listen-address` and restart it. It has no login, so only do this on a network you trust.

## Card temperatures (optional)

`xpu-smi` only reports temperatures to root. To show them on the Card page, allow that one command with
`sudo visudo -f /etc/sudoers.d/local-llm-gpu-temps`, using the same account as the service:

```
CHANGE_ME ALL=(root) NOPASSWD: /usr/bin/xpu-smi dump -d 0 -m 3\,4 -n 1
```

Without this rule, the page works but shows no temperatures.
