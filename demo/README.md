# ActICL 可视化 Demo

「自由问答」支持文字输入、单张图片和连续追问。图像示例来自项目已下载的 Flickr30k 示例池。

「数据集体验」从冻结的留出集中随机抽题，支持 ScienceQA、VQAv2、CIFAR-100 和 Flickr30k。可以选 ActICL 自适应、ActICL 固定数量、相似度检索、随机选例或零样本。支持指定数量的策略可选 1 至 4 条。回答报告展示参考答案、任务得分、保留的示例、资源开销和工具记录。参考答案在作答后展示。

「实验结果」按数据集和选例设置查看 8,000 道留出题的主评测。得分图包括零样本、随机 4 条、相似度 4 条、SFT 和联合 RL，还可查看选例开销。消融表展示四组结果和相对同学习率对照组的分数变化。刷新页面或点击「刷新结果」即可重新读取保存的评测。

## 导出截图

三个页面均可通过右上角的「导出截图」在浏览器中生成完整页面 PNG。

| 页面 | 截图内容 | 文件名示例 |
|---|---|---|
| 自由问答 | 当前对话和已显示的图片，含滚动区域内的聊天记录 | `自由问答-2027-01-02T14-30-00Z.png` |
| 数据集体验 | 当前题目、作答设置和已显示的回答报告 | `ScienceQA-sqa_06668-ActICL固定4条.png` |
| 实验结果 | 当前筛选下的图表和完整消融表 | `实验结果-VQAv2-自适应.png` |

实验结果页在窄屏上会用较宽的版式导出，以便保留消融表的所有列。

## 在服务器上预览

在项目根目录运行以下命令。

```bash
source ~/venvs/main/bin/activate
python -m demo.server --check
python -m demo.server --mode mock --port 7860
```

`--check` 会检查页面资源、四个数据集的抽题和回放样例，以及主评测与消融汇总。它完成后退出。服务默认监听服务器的 `127.0.0.1:7860`。模拟模式下，自由问答返回模拟回复。数据集体验的自适应、固定 4 条、相似度 4 条、随机 4 条和零样本优先回放已保存的同题评测。其余数量使用参考答案演示，得分留空。模拟模式在 CPU 上运行。

在自己电脑的终端建立端口转发，把 `USER@SERVER` 替换成你平时连接服务器时使用的账号和地址。

```bash
ssh -N -L 7860:127.0.0.1:7860 USER@SERVER
```

然后在电脑浏览器打开 `http://127.0.0.1:7860/`。也可通过 VS Code Remote SSH 的「端口」面板转发 7860。

## 使用空闲 GPU 进行真实演示

选择一张有权限使用且处于空闲状态的物理卡。以物理 GPU 5 为例，`CUDA_VISIBLE_DEVICES=5` 使该卡在进程内编号为 0。旧参数 `--enable-model` 同样可用。真实模式在收到首条推理请求时才加载本地 Qwen2.5-VL-7B-Instruct。

```bash
source ~/venvs/main/bin/activate
export PYTHONPATH="/tmp/acticl-peft${PYTHONPATH:+:$PYTHONPATH}"
CUDA_VISIBLE_DEVICES=5 python -m demo.server --mode live --gpu 0 --check
CUDA_VISIBLE_DEVICES=5 python -m demo.server --mode live --gpu 0 --port 7860
```

如果 PEFT 已安装在当前虚拟环境中，可以省略 `PYTHONPATH` 这一行。真实模式的 `--check` 额外检查依赖、本地权重和 CLIP 配置，也在 CPU 上完成。演示结束后在服务终端按 `Ctrl+C` 即可释放该进程占用的 GPU 显存。

自由问答、零样本、随机选例和相似度检索复用同一份底座。两种 ActICL 设置首次使用时才加载联合 RL 适配器，并执行检索、读取、筛选和作答流程。CLIP 检索使用 CPU。可通过 `--checkpoint` 和 `--adapter` 指定本地路径。

图片支持 PNG、JPG 和 WebP，每轮最多一张、最大 4 MB。推理时保留最近四轮问答和当前问题。新对话会清空当前浏览器页面中的记录。
