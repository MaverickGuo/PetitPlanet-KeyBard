# KeyBard — 《星布谷地》(Petit Planet) 笛子自动做谱 & 通用有限音集演奏工具

专为 **《星布谷地》（Petit Planet）** 笛子演奏打造（默认预设：七键 `do re mi fa so la ti` → `A S D F J K L`），把任意音乐（**音频文件**或 **MIDI 曲谱**）自动提取主旋律、智能映射到**有限音集**，生成可试听的笛子音频、简谱与按键时间轴，并一键导出为**鼠标宏（支持迈从 M HUB 等板载宏）**。

> 核心映射算法与具体游戏解耦，只需通过 `--notes` 与 `--keys` 参数即可无缝迁移到**任意有限音集乐器**（五声音阶、原神风物之诗琴、FF14 诗人等）。

---

## 核心工作流

```text
路线 A（音频）: 原曲 (.flac/.mp3/.wav)
               ──▶ extract_melody.py (Demucs 人声分离 + torchcrepe 音高)
                   或 extract_melody_poly.py (纯音乐 Basic Pitch + 天际线)
               ──▶ notes.json + f0.npz

路线 B（MIDI）: 曲谱 (.mid，轻量无 GPU 需求，推荐优先使用)
               ──▶ midi_to_notes.py (和弦天际线单音化，适配笛子单音)
               ──▶ notes.json + f0.npz

共同下游:      notes.json + f0.npz
               ──▶ map_to_keys.py / batch_map.py (Viterbi 句内映射 + DP 句间换调)
               ──▶ highlight.py (自相似副歌检测 → 精华片段 + 去空白全曲 + 笛子试听 .wav)
               ──▶ export_mhub_macro.py (导出鼠标宏 JSON，超 1008 事件自动按停顿分段)
```

---

## 安装环境

推荐使用 Python 3.10+（conda / venv 均可）：

```bash
# 路线 B（仅处理 MIDI → 有限音集 → 鼠标宏，轻量级，无需 GPU）
pip install -r requirements-midi.txt

# 路线 A（完整版，含 Demucs 人声分离 + torchcrepe 音高提取，建议带 CUDA GPU）
pip install -r requirements.txt
```

---

## 快速上手（《星布谷地》Petit Planet 笛子七键）

### 方式一：从 MIDI 开始（推荐，精度最高）

```bash
# 1. 提取单音主旋律（自动选择右手/主旋律轨，和弦取最高音并截断重音）
python midi_to_notes.py "path/to/song.mid" --out out_midi

# 2. 映射到星布谷地笛子七键（A S D F J K L），生成笛子音色试听与简谱
python map_to_keys.py "out_midi/<曲名>/notes.json" --hold sustain --tag best

# 3. 提取精华副歌片段 + 去掉开头空白的整首版本
python highlight.py "out_midi/<曲名>/best/mapped.json"

# 4. 导出迈从 M HUB 鼠标宏 JSON（type=1 为按一下循环、再按停止）
python export_mhub_macro.py "out_midi/<曲名>/best/highlight/keys.csv" \
  --name "<曲名>_精华" --type 1 -o "macros/<曲名>_精华.json"
```

如果全曲超过板载单宏上限（1008 事件），可加 `--split` 按乐句自然停顿自动切段并打包 `.zip`，或用 `--start` / `--end` 手动截取黄金乐段吃满单个宏：

```bash
# 手动截取 0s ~ 88.5s 并设置精准卡拍循环留白
python export_mhub_macro.py "out_midi/<曲名>/best/keys.csv" \
  --start 0 --end 88.5 --loop-gap 2308 \
  --name "<曲名>_上半场" --type 1 -o "macros/<曲名>_上半场.json"

# 或自动分段打包
python export_mhub_macro.py "out_midi/<曲名>/best/full/keys.csv" \
  --name "<曲名>_整首" --split -o macros/
```

> **提示（M HUB 写入板载宏）**：绑定或覆盖**较长的鼠标宏**（几百个事件，需连续发送上百个 HID 分包）时，**建议先把鼠标切换为有线（USB 直连）模式再写入**。在 2.4G 无线模式下写入长宏可能发生分包超时/写入失败，表现为无论怎么改绑定，按下侧键触发的依然是板载里残留的旧宏；有线写入完成后即可拔线切回无线正常使用。

### 方式二：从原曲音频（FLAC / MP3 / WAV）开始

```bash
# 1. 分离人声并提取主旋律（纯音乐可用 --stem other 或 --stem none）
python extract_melody.py "path/to/song.flac"

# 2. 映射到七键（可加 --mix 生成原曲+笛子叠加对比试听）
python map_to_keys.py "out/<歌名>/notes.json" --hold sustain --mix "path/to/song.flac"

# 3. 网格调参（自动寻找最优移调/换调/连音参数）
python batch_map.py --hold sustain
```

---

## 迁移到任意有限音集

`map_to_keys.py` 不写死七键或特定音阶，通过 `--notes` 和 `--keys` 即可适配任意游戏乐器：

```bash
# 例 1：五声音阶（宫商角徵羽）
python map_to_keys.py "out_midi/<曲名>/notes.json" \
  --notes "C4 D4 E4 G4 A4" --keys "A S D F G"

# 例 2：双八度 14 键乐器
python map_to_keys.py "out_midi/<曲名>/notes.json" \
  --notes "C4 D4 E4 F4 G4 A4 B4 C5 D5 E5 F5 G5 A5 B5" \
  --keys "Z X C V B N M A S D F G H J"

# 例 3：弹拨乐器（非长按持续音，仅触发点按）
python map_to_keys.py "out_midi/<曲名>/notes.json" --hold tap
```

---

## 映射算法简介

当可用音符极少（例如仅 7 个单音）时，强求全曲固定调号往往会导致大量跑调或频繁折八度。人耳辨识旋律主要依赖**乐句内部的音程走向与节奏**：

1. **音准校正 & 乐句切分**：按停顿（`--phrase-gap`，默认 `0.5s`）切分乐句；
2. **句内 Viterbi**：为每个候选移调量寻找最优键位序列，综合音级距离（八度折叠）、跨八度惩罚、相邻音程差与上下行方向保持；
3. **句间 DP 换调**：外层动态规划在乐句边界选择最优移调，`--switch-cost` 控制换调保守程度（`--mode global` 可退化为全局单一移调）；
4. **自动评估（`evaluate.py`）**：从连贯度、音级/音程还原度、跳变控制等维度自动打分辅助调参（最终效果仍建议配合生成的 `preview.wav` 人耳试听确认）。

---

## 开箱即用成品示例

见 [examples/](examples/README.md)，内置 2 首面向《星布谷地》（Petit Planet）笛子调优好的成品，均包含 **M HUB 鼠标宏 JSON** 与 **简谱+按键双行谱子**（既可一键导入宏自动演奏，也可对照谱子直接手弹）：
- **无中生有**：[`无中生有.json`](examples/无中生有.json) ｜ [`无中生有_谱子.md`](examples/无中生有_谱子.md)
- **DAMIDAMI**：[`DAMIDAMI.json`](examples/DAMIDAMI.json) ｜ [`DAMIDAMI_谱子.md`](examples/DAMIDAMI_谱子.md)

---

## 目录说明

| 文件 | 说明 |
| --- | --- |
| `extract_melody.py` | 音频人声分离（Demucs）+ 音高提取（torchcrepe） |
| `extract_melody_poly.py` | 纯音乐多声部转录（Basic Pitch）+ 天际线旋律提取 |
| `salience.py` | 频谱旋律显著度评估 |
| `midi_to_notes.py` | 标准 MIDI 主旋律单音提取（适配笛子等单音乐器） |
| `map_to_keys.py` | 有限音集映射核心（Viterbi + 句间 DP + 笛子/弹拨合成试听） |
| `evaluate.py` | 映射质量自动评分 |
| `tune.py` / `batch_map.py` | 单曲 / 批量网格调参 |
| `highlight.py` | 音高自相似副歌检测，导出精华片段与去空白全曲 |
| `export_mhub_macro.py` | 导出迈从 M HUB 鼠标宏 JSON（支持超限自动分段打包） |
| `examples/` | 成品鼠标宏 JSON 与对应简谱示例 |

---

## License

[MIT](LICENSE)
