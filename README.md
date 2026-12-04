# MiniCPM5 Fast for MLX-Serve

这是 [面壁 MiniCPM5-15B-A2.5B MLX 4-bit](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-MLX) 的 Apple Silicon 本地推理插件，适配 [MLX-Serve 26.11.2](https://github.com/ddalcu/mlx-serve/releases/tag/v26.11.2)。

## 本地实测

Apple M5 Pro，16 核 GPU，48 GB 统一内存。单请求、短提示、关闭思考、贪心生成 128 token。表中是三次独立启动合计每题 9 轮的解码速度中位数，计时从首个到最后一个文本事件。

| 测试任务 | 解码速度中位数 |
| --- | ---: |
| 中文解释 | 114.1 token/s |
| Python 代码 | 113.2 token/s |

[原始数据与测速条件](benchmarks/m5-pro.json)包含各轮文本、输入 token、首 token 延迟和速度。

同一台机器在 v0.25.0 和 2,560 分块下，8,192 token 冷预填充实测为 1,281 token/s，约 24K token 的四轮测试为 954–1,055 token/s。一条 24,583 token 的合成请求命中 24,576 token，端到端耗时从冷跑的 23.96 秒降到 0.40 秒。两次请求各生成 12 token，输出一致。

## 编译和安装

需要 Apple Silicon Mac、MLX-Serve 26.11.2、Zig 0.17.0 和 [uv](https://docs.astral.sh/uv/)。先在 MLX-Serve 设置中开启外部插件。在仓库根目录运行：

```sh
curl -fL -O https://github.com/ddalcu/mlx-serve/releases/download/v26.11.2/mlx-serve-plugin-kit-26.11.2.tar.gz
printf '%s\n' 'b2f9c8a0f578e99475005616d0a218189088bf08a37bf0b8479e1422bcda3930  mlx-serve-plugin-kit-26.11.2.tar.gz' | shasum -a 256 -c -
tar -xzf mlx-serve-plugin-kit-26.11.2.tar.gz

(cd minicpm5_greedy && zig build -Doptimize=ReleaseFast)

engine=/Applications/MLX-Serve.app/Contents/MacOS/mlx-serve
plugin="$PWD/minicpm5_greedy/zig-out/lib/libminicpm5_greedy.dylib"
"$engine" plugin check "$plugin"
"$engine" plugin install "$plugin" --yes
```

## 准备模型并启动

下载固定版本的官方权重。已有该版本时可用现有目录作为 `source`。源目录与目标目录须位于同一个文件系统，且目标目录尚未存在。脚本会校验权重 SHA-256，通过硬链接复用原文件，并生成约 160 MiB 的辅助词表权重。

```sh
source="$HOME/.mlx-serve/models/openbmb/MiniCPM5-15B-A2.5B-4bit"
target="$HOME/.mlx-serve/models/local/MiniCPM5-15B-A2.5B-4bit-Fast"

uv run --python 3.12 --with huggingface-hub hf download \
  openbmb/MiniCPM5-15B-A2.5B-MLX \
  --revision cbc210b38e5af5c0992ac159dd4814ddc68c9239 \
  --local-dir "$source"
uv run --python 3.12 --with mlx==0.32.5 python prepare-fast-model.py "$source" "$target"

./serve-fast.sh
```

本地 API 为 `http://127.0.0.1:19787/v1`，模型 ID 为 `MiniCPM5-15B-A2.5B-4bit-Fast`。启动器的默认上下文上限为 524,288 token，预填充分块为 2,560 token，实际可处理长度受可用内存制约。[解码实测](benchmarks/m5-pro.json)使用 2,048 上下文窗口和短提示。可通过 `MINICPM5_CTX`、`MINICPM5_PORT` 和 `MINICPM5_PREFILL_CHUNK` 调整参数。内存余量较少时可降低预填充分块大小。

插件在 GPU 内存中保留最近一条 512 到 32,768 token 的纯文本提示对应的 KV，并按原始 token ID 查找下一轮的相同前缀。短请求不替换这条缓存。命中数量通过 API 的 `usage.prompt_tokens_details.cached_tokens` 返回。设置 `MINICPM5_PREFIX_CACHE=0` 可禁用插件的跨请求缓存。

```sh
curl -fsS http://127.0.0.1:19787/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"MiniCPM5-15B-A2.5B-4bit-Fast","messages":[{"role":"user","content":"请用三个例子解释缓存。"}],"temperature":0,"max_tokens":256,"chat_template_kwargs":{"enable_thinking":false}}'
```

## 复现测速

用 `MINICPM5_CTX=2048 ./serve-fast.sh` 启动服务，再从另一个终端运行以下命令。脚本先预热，再交替测试两题各三轮。复现整组数据时，独立重启服务三次，每次另存一份结果。

```sh
uv run --python 3.12 --with requests --with transformers==5.25.1 \
  python bench_serve.py fast-run1 --output fast-run1.json
```

## 实现

插件合并一部分 Metal 路由专家、共享专家和归一化算子。在贪心解码时，先计算 4-bit 近似词表分数，再以原始 BF16 权重复核可能胜出的候选。需要随机采样、惩罚项或 logprobs 时计算完整词表。运行 `./serve-fast.sh full` 可强制使用完整词表路径。默认启动模式使用 MLX-Serve 的原生单 token 回调，每次提交一个 token。测速期间未加载 DSpark 草稿权重。

## 许可证

本仓库源码采用 [MIT](LICENSE)。MLX-Serve SDK 和模型由各自的上游项目分发。模型权重适用[面壁的 Apache-2.0 许可证](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-MLX/blob/cbc210b38e5af5c0992ac159dd4814ddc68c9239/README.md)。
