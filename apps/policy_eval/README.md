# Policy Lab · X1 真机评测（`apps/policy_eval`）

[GitHub Pages 公开站](https://zyh-lightyear.github.io/x1-policy-lab/) · [发布仓库](https://github.com/ZYH-Lightyear/x1-policy-lab)

## 本地启动

```bash
node apps/policy_eval/server.mjs
```

默认监听 `http://127.0.0.1:18797/`（可通过 `PORT` 环境变量覆盖）。`apps/policy_eval/catalog.json` 中的 `views` 统一相对仓库根目录 `<repo>` 解析，`poster` 与 `art` 相对 `apps/policy_eval/site` 解析。

## 静态导出与发布

- `node apps/policy_eval/export.mjs`：导出不含原片的只读 `dist/`。
- `node apps/policy_eval/export.mjs --portable`：导出包含每条实验主视频的离线便携目录 `portable/`。
- `bash apps/policy_eval/deploy/pages.sh`：使用 `${POLICY_PYTHON:-<repo>/.venv/bin/python}` 压缩生成 WebP 封面与 Pages 视频并推送至 `pages/`。
- `bash apps/policy_eval/deploy/publish.sh`：同步便携站点与原片至远端归档主机。
