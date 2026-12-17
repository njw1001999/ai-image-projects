# 老照片智能修复与彩色化

分阶段流水线：LaMa 缺陷修复 → DDColor 语义上色 → Real-ESRGAN 仅超分亮度 → GFPGAN 人脸结构残差 → LAB 后处理。
前端 Vue3（对比滑块 / 画笔掩码 / 点选上色），后端 FastAPI + PostgreSQL 状态机，单卡全局串行，内容寻址缓存让 hint 走秒级路径。

> **仓库说明**：本目录已包含真实权重（`weights/`、`gfpgan/weights/`，大文件为 `.part-*` 分片）、测试样例（`data/demo/`）、完整评测结果与过程效果图。首次克隆后请先在仓库根目录运行 `python tools/restore_large_files.py` 还原拆分的大文件；stub 模式无需权重、安装依赖后即可直接运行。DDColor 权重（约 870 MB）由 modelscope 首次运行时自动下载到 `~/.cache/modelscope`。

## 1. 为什么这样拆

核心是把「一次性重活」和「可反复微调的轻活」分开：

```
原图 ──► preprocess ──► inpaint(LaMa, 原分辨率)
                │                 │
                │                 ├──► sr(ESRGAN, 只放大中性灰 sRGB) ──► L_h 缓存
                │                 │
                │                 └──► colorize(DDColor, 低分辨率 ab) ──► ab₀
                │                                   │
                └────────────► composite(引导滤波 ab₀→ab_h, 与 L_h 合成)
                                                    │
                                              face(GFPGAN 高频 L 残差 + 身份权重)
                                                    │
                                              post(LAB 肤色先验/限幅/色平衡) ──► 成图
```

- **L 与 ab 解耦**：hint 只改 ab，`L_h` 直接复用 → 交互只重跑 colorize/composite/face/post 四个轻阶段。实测 3072×2974 上约 6s（stub / CPU），缓存命中时整条流水线 <1s。
- **超分只吃中性灰 sRGB**：`L* → lab2rgb(a=b=0) → ESRGAN → rgb2lab 取 L*`，全程不混 Y，避免中间 gamma 误差。
- **引导滤波系数上采样**：`I_l` 必须是 `I_h_smooth` 的下采样，系数算在低分辨率、应用在高分辨率，否则边缘出光晕。
- **GFPGAN 只取结构**：`highpass(L_gfpgan − L_h)` 按 `w_id × feather` 叠回 `L_h`，ab 不动，色彩来源只有 DDColor。
- **post 三条防串色规则**（都在 LAB 里，只动 ab）：
  1. `flat_unify`：低梯度区改用大半径平滑后的 ab，解决同一件白毛领一半偏黄一半偏绿的块间色相跳变；
  2. `white_anchor`：近白且平坦的像素（毛领/衬衫/墙面）把 ab 软拉到奶油白 —— 灰度里没有颜色证据的地方不该出现饱和色；
  3. `hl_taper`：`L*>92` 或 `<8` 时色度软衰减到 0，过曝高光不涂青绿。
- **全局 GPU 串行**：`pg_advisory_lock`（SQLite 模式用文件锁）包住整个推理，四个模型进程不会同时抢显存。
- **内容寻址缓存**：`artifact key = stage:版本:sha256(输入 key + 参数 + adapter 指纹)`，指纹 = `mode|model|模型实现版本|权重文件哈希`。切 stub/real、换权重、换 hint、换掩码都只会让 key 变化，不会命中错产物。
- **统一坐标系**：`_canonical_rect` 是裁剪（EXIF/自动裁边）的唯一入口；掩码与 hint 持久化在**源图坐标**，各阶段按当前 `crop_rect` 换到 canonical（超分前），杜绝裁边后的偏移补丁。

## 2. 目录

```
backend/app/
  lab.py          单一口径 CIELAB(D65)，全链路只允许走这里
  guided.py       fast guided filter（系数上采样）
  hints.py        测地距离传播 + ab 凸组合
  geometry.py     Frame / tile padding / 羽化掩码
  storage.py      内容寻址 artifact store
  db.py           PostgreSQL/SQLite 状态机（SKIP LOCKED 领取）
  gpu.py          全局 GPU 锁
  adapters.py     四个模型适配器（stub + 真实权重两条路径）
  stages.py       七个阶段
  orchestrator.py 派发、缓存命中、hint/掩码入口
  worker.py       轮询 worker，可 --stages 限定阶段
  main.py         FastAPI 路由
frontend/         Vue3 + Vite
eval/             指标与消融
docker/           一模型一镜像
tests/            端到端与缓存/hint 行为测试
```

## 3. 快速开始（stub 模式，无需 GPU）

stub 用确定性算法替代四个模型，只为跑通编排、缓存、交互和评测；输出会标记 `mode: "stub"`。

```bash
pip install -r requirements.txt
# macOS / Linux
export PYTHONPATH=backend
# Windows PowerShell
# $env:PYTHONPATH="backend"

# 起 API（内部线程串行跑流水线）
uvicorn app.main:app --reload --port 8000

# 或者独立 worker（与 API 分离部署时）
python -m app.worker

# 前端
cd frontend && npm install && npm run dev   # http://localhost:5173
```

离线跑一张图：

```bash
python scripts/run_demo.py data/demo/old.png demo
```

测试：

```bash
pytest tests -q                      # 含“切模式必须 miss”的缓存键测试
python scripts/reset_cache.py        # 回收 artifacts 与任务库
```

## 4. 接真实权重

1. 权重放进 `weights/`（代码与 compose 挂载都指向这里）：

   | 文件 | 来源 |
   |---|---|
   | `RealESRGAN_x4plus.pth` | Real-ESRGAN v0.1.0 release |
   | `GFPGANv1.4.pth` | GFPGAN v1.3.0 release |
   | `lama.pt` | big-lama torchscript（simple-lama 0.1.2 release） |
   | DDColor | 首次运行由 modelscope 拉取，缓存在 `~/.cache/modelscope`，指纹里记其 `pytorch_model.pt` 哈希 |

2. 用隔离 venv 装真实依赖（与 stub 基础环境不共用 site-packages）：

   ```powershell
   pwsh scripts/setup_real_venv.ps1     # 生成 .venv-real
   ```

   固定版本见 `requirements-real.txt`：`basicsr==1.4.2`、`gfpgan==1.3.8`、`facexlib==0.3.0`、`realesrgan==0.3.0`；`simple-lama-inpainting` 以 `--no-deps` 安装以保留现代 numpy/opencv。basicsr 1.4.2 的两处兼容补丁（`setup.py` 版本读取、`functional_tensor` 导入）已固化在 `third_party/basicsr-1.4.2`。

3. 用 `.venv-real` 起 worker 并 `PHOTO_REAL=1`。实测 1024×1024 CPU 首轮：inpaint 5.6s、sr 87.7s、colorize 4.5s、face 2.5s、post 2.2s；hint 重算只命中 colorize/composite/face/post，`L_h` 复用。
4. 验收：每个带模型阶段的 artifact meta 里 adapter `mode="real"`、`note=""`；任何模型加载失败都会回退 stub，并把原因写进 `note`，不会静默假装成功。

## 5. 冒烟测试

```bash
python scripts/smoke_http.py data/demo/old.png   # 起服务、上传、轮询、点选、计时
```

## 6. API

| 方法 | 路径 | 说明 |
|---|---|---|
| POST | `/api/tasks` | 上传图片，返回 task_id |
| GET | `/api/tasks/{id}` | 状态、阶段进度、耗时、人脸融合权重；含 `outputs`（各阶段产物 key，前端缓存键）、`crop_rect`/`orig_size`、`trim`、`cracks`、`sr_tiles` |
| POST | `/api/tasks/{id}/hints` | 点选颜色，`{points:[{x,y,color}]}`，入参坐标用当前 canonical；**落库转成源图坐标** |
| POST | `/api/tasks/{id}/mask` | 画笔掩码 PNG，尺寸必须等于当前 canonical；服务端贴回源图画幅存 `frame="source"` |
| GET | `/api/tasks/{id}/cracks` | 裂纹候选列表（id/points/span_ratio/pass_ratio/sym/…） |
| GET | `/api/tasks/{id}/cracks.png` | 疑似裂纹叠加图（canonical 上橙色候选线 + 编号） |
| POST | `/api/tasks/{id}/cracks/confirm` | `{ids:null|[int]}`：把候选线画进源图坐标掩码（21px + 两端延到画幅边）并与旧掩码并集，重跑 inpaint |
| POST | `/api/tasks/{id}/preprocess` | `{trim_border?, crack_auto?}`：开关自动裁边 / 自动并入裂纹掩码；仅变更时 version+1 并 advance |
| GET | `/api/tasks/{id}/stages` | 每次 stage_run 的状态与耗时 |
| GET | `/api/tasks/{id}/confidence.png` | 颜色置信度热区（RGBA，可失信处暖红、可信处全透明，直接叠在成图上） |
| POST | `/api/tasks/{id}/colorfix` | 自动修复色斑，`{enabled, strength}`，只重算 composite→face→post |
| POST | `/api/tasks/{id}/semantic` | 语义校验（默认关闭），`{grid, tol, backend}`；只读不重算，返回红/琥珀框与叠加图 |

`/semantic` 的返回里 `count`/`near_count` 是**截断后**的条数（UI 最多各 64 个框），
`count_all` 是全量；`overlay` 是 `data:image/png;base64,...`，前端直接当图层。
报告按 `post` 产物 key + `grid/tol/backend` 缓存，同一张图反复点只读缓存。

hint 响应里的 `enqueued` 会列出真正需要重跑的阶段；`sr` 不在里面就说明命中了 `L_h` 缓存。

## 6.1 颜色置信度与色斑抑制

DDColor 的失败模式不是整体偏色，而是**局部幻觉**：大片没有纹理证据的区域（毛领、墙面、
过曝背景）被整块涂成墨绿/橄榄。链路里分三处处理，都基于同一张置信度图：

`backend/app/colorfix.py::confidence_map()` 在**低分辨率 ab 网格**上算（幻觉就发生在那层，
等高分再算会被引导滤波的系数上采样提前扩散）。四项证据全部只在低结构区成立，所以都乘 `flat`：

| 项 | 含义 | 为什么这样设计 |
|---|---|---|
| `hue_opp`（主项） | 偏离本图主色调极性、且落在 `a<0 & b>0` 橄榄象限 | 暖调肖像里的冷斑几乎总是幻觉；真实冷色物体（蓝衣）`b<0`，不会被误判。带 0.6·\|a_ref\| 死区，否则正常波动也会被罚 |
| `chroma` | 平坦区的绝对色度（小权重） | 无纹理时色相全靠语义先验 |
| `seam` | 色度有边、亮度没边，按距缝距离衰减 | 真实物体的色边界通常伴随亮度变化。只保留连通块 ≥0.2% 面积的大缝，散点色边会让该项退化成全图惩罚 |
| `white_prior` | L>74 的高光却带明显色度 | 强光区本应接近中性 |
| `extreme` | L>90 或 <10 | 灰度两端没有颜色证据 |

肤色（LAB 肤色带，羽化）对整个 blob 豁免——平坦脸颊是唯一"平坦但颜色重要"的地方，
而且肤色由 face 阶段单独负责，不该在这里被去色。

`suppress_blotches()` 做三件事，顺序有意义：

1. **邻域先验只用高置信像素**（权重 `conf²`）。用保留系数当权重等于拿污染数据修污染——
   大块色斑的"邻域"本身也是斑。
2. 低置信处按 `neutral_w·(1-conf) + neutral_hue·hue_opp·(1-c)` 往中性灰混，越不可信越灰。
3. **色相锁定**：只把色相旋转到本图主色调方向（`hue_anchor=(a_ref,b_ref)`），
   **色度模长不变**。毛领阴影被涂成橄榄黄绿时，去色会把毛领层次一起洗掉，
   转而旋色相既去绿偏又保住明暗——这也是调色师的做法。

post 收尾再按同一张置信度压一次色度（`conf_taper`，肤色豁免），
因为"邻域也是斑"时 composite 会留残余色偏。

前端：`GET /confidence.png` 直接当图层叠加（`top_frac` 分位裁剪，任何照片都只标最不可信的
4%，不会糊满红色）；切到"点选上色"时自动打开热区；"自动修复色斑"按钮改
`composite.blotch_*` 参数再 advance，命中上游缓存，实测 2.3 s 出图。

实测（Vilma Bánky 1928，700×922，CPU）：右侧背景色偏 `a*` 从 **−11.2 → −1.3**、
色度 **12.0 → 6.8**；hint 局部性 ΔE 半径内 1.65 / 半径外 0.08，半径外 ΔE>2 占比 **0.05%**。

### 6.2 多峰色相锚点与自适应强度

单主色调假设在**本来就有两个正经颜色**的图上必然出错：雪景红衣、彩色招牌、绿背景人像。
全图只有一个 `a_ref` 时，红大衣就是"反向色相"，自动修复会把它去色。

现在 `confidence_map()` 在**有纹理像素**上对 ab 做 2 簇确定性 k-means（初始化取中位数 +
最远点，无随机种子），每个像素只跟自己所属的那一簇比：

1. 簇中心过近（<4）直接合并——同一个色的明暗两侧不该算两个主色。
2. 支持度 <8% 的小簇并回最近的大簇。这条是必需的：一块平坦色斑只有边缘一圈像素算
   "有纹理"，那圈像素足够单开一簇，色斑就自己给自己当锚点、彻底免疫抑制。
3. `hue_opp` 用逐像素锚点算，同时保留一条**全局橄榄兜底**：`a<0 & b>0` 的平坦块
   不管聚出几簇都按反向色相处理。没有兜底时，大片暗黄毛领会把簇锚点拉到 `b≈20`，
   之后真正的墨绿块"与自己这簇同向"就被赦免了（实测 Vilma 图确实如此）。
4. 双峰系数 `BC=(g1²+1)/(g2+3)`（均匀≈0.556、单峰正态≈0.33）≥ 0.55 且簇数 >1 时
   判定 `multi_peak`：`blotch_strength` 自动降到 40%、**关掉色相锁定**，只留
   "孤立大饱和块去色"（`chroma_excess`，相对所属簇的色度超出量）。多簇图里往任何
   单一色相旋转都是错的。

Vilma 实测：两簇 `(13.0,18.2)` / `(−3.6,19.6)`，`BC=0.361` → 不算强双峰，强度与
色相锁定照旧；右侧背景仍被压回中性（`a*=−0.9`）。雪景红衣合成用例：多峰下大衣置信
0.91、单峰 0.65（差额来自色度项，色相项在暖侧本就不罚）。

### 6.3 代码内容哈希替代手工版本号

手工 bump `v` 咬过两次（改 `face_color_fix` 后忘改版本 → 新代码被缓存跳过；给 face
产物加数组后 post 静默走缺省分支）。现在 key 里带**实现文件的代码哈希**：

```
stage_params() → p["_code"] = code_hash(stage)   # sha256(文件内容)[:8]
```

每个阶段映射到自己的最小闭包（`composite`: stages/colorfix/lab/geometry；`face` 另加
detect/adapters …）。代价是 `stages.py` 被所有阶段共享，改它会让全部阶段失效——这是
安全侧的取舍：宁可多算一次，也不能让"改了代码但命中旧产物"再发生。`DEFAULT_PARAMS`
里的 `v` 已全部移除，`tests/test_versioning.py` 直接断言"换代码哈希必须 miss、
只失效该阶段"。

## 6.4 语义颜色校验（按需，默认关闭）

低层统计判据抓不到"蓝色呢帽"：蓝色在 ab 空间完全正常，错的只是**这顶帽子不该是蓝的**。
这类错误只能靠"物体是什么"的先验，所以单独一层、单独一条链路：

- `POST /api/tasks/{id}/semantic` 跑在最终图上，**只读**：不 advance、不重算任何阶段，
  报告按 `post key + grid/tol/backend` 缓存，反复点只读缓存。
- 8×8 / 16×16 patch（默认 16，UI 用 16）；每块算 L\*、ab、色度与纹理。
- **场景先验**：检测到人脸 → 人像材质表（中性 / 皮肤 / 发色 / 深色布料 / 奶油毛 / 木 / 金属），
  **没有树叶草地**；没人脸 → 通用表（含 foliage / sky / brick）。同一块 13 色度橄榄绿，
  在风景照里像草地，在人像棚拍里谁都不是。
- 归类顺序是关键：**先按材质表归类，再决定判据**。归到 `skin` 且落人脸框内，才用肤色轨迹
  （±12 内正常、8–12 记琥珀、>12 记红）；归到毛领/发丝/深色布料的走它们自己的色域。
  首版按"框内一律查肤色"实现，一条脸出了 1167 个假框，全是 L≈99 的镜面高光。
- 输出两档：红框 = 越界；琥珀框 = 差一点越界（`near_miss`）。两者都不做自动修改，
  只在前端高亮引导点选——语义层是提示，不是判决。
- `backend=clip` 是可选路径：CLIP zero-shot 给 patch 分类再查该类先验色域。本机没有
  transformers 与权重，`clip_available()` 为假时返回 `None` 并自动退回模板，报告里写明
  `backend`，不假装跑过。

实测（Vilma，1400×1844）：

| 输入 | 红框 | 琥珀框 | 位置 |
|---|---|---|---|
| `composite`（色斑抑制后、人脸修正前） | 69 | 64 | 集中在脸颊/下颌（`skin_off_trajectory`），右下角有残余墨绿 |
| `post`（最终图） | 0 | 7 | 只剩右下角那条青绿色边 |

这组数字同时说明两件事：语义层能独立指出"这张脸的颜色暂时不对"（face 阶段确实修了它），
以及抑制后同一区域从"越界"退到"差一点越界"——红色消失不是把阈值调松了，是颜色真的回到了
可解释的范围。

### 6.5 死区绝对下限 `hue_dead_min`

`hue_opp` 的死区是 `0.6·|a_ref|+1`。低对比图 `a_ref` 很小（实测把 Vilma 的 ab 缩到 0.4 倍后
`a_ref=1.9` → 死区 2.14），几乎任何偏橄榄向的正常淡色都被判离群；这时的修正是给死区加
**绝对下限** `dead = max(0.6|a_ref|+1, hue_dead_min)`，默认 `hue_dead_min=5`（全局橄榄兜底
那一项同式）。实测（`scripts/diag_deadzone.py`，Vilma colorize 输出缩色度模拟低对比）：

| scale | a_ref | hue_opp 命中% 现状→ε=5 | 低置信占比% | 色度保留 c_keep |
|---|---|---|---|---|
| 1.0 | 4.7 | 50.5 → 44.1 | 28.7 → 27.0 | 0.934 → 0.942 |
| 0.4 | 1.9 | 22.5 → 6.0 | 4.74 → 0.68 | 0.988 → 0.997 |
| 0.25 | 1.2 | 7.2 → 1.9 | 0.42 → 0.00 | 1.000 → 1.002 |

注入墨绿块 (a=−11.2, b=9)：scale=1.0 时 `hue_opp` 仍 0.850（不受 ε 影响）；scale=0.4 时
0.699 vs 0.850，块内 |ab| 14.4→8.1（无 ε 时 7.5）——仍被压，只是不像死区塌缩时那么狠。
在合成 GT 上不生效（`a_ref=28.6` → 死区 18.16 > 5，重跑 eval 数字完全不变），符合预期。

`hue_neutral_skip`（|ab|<ε 近中性像素跳过抑制）默认 **0**（关闭）：实测"放行"会小幅拉低
色度保留（0.934→0.931、0.988→0.981，原实现 `conf=1` 更差到 0.914），而 washout 像素色度
99.9% >8 根本不在近中性区——没有收益。参数保留在 `suppress_blotches(neutral_skip=...)`，
需要时再说。

## 6.6 裂纹候选提示层（几何 Hough + 用户确认后修）

`backend/app/cracks.py` 在预处理 canonical 的 `wb` 上跑纯几何判据（与像素颜色学习无关）：

L×2.55 → 11×11 椭圆核白顶帽（thr 6）→ 去四周 border=max(10, 0.025×短边) →
HoughLinesP（minLen 0.15×短边、maxGap 0.05×短边）→ theta/rho 聚类去重 →
±5px 带内 PCA 精修 → 每 2px 采样：法向 ±3.5px 峰对齐、两侧 ±4px 亮度落差 ≥4、
对称度 `min/max ≥ 0.50`、脊线饱和度 ≤0.35、跨度 ≥0.30×短边、`straight_rms ≤ 2.5`、
`pass_ratio ≥ 0.55`、`run_ratio ≥ 0.15`、sym 中位 ≥0.72。

- **默认只提示不修**（`crack_hough=True, crack_auto=False`）：候选以橙色线和编号叠在
  canonical 原图上（前端"疑似裂纹 (N)"复选框，切到画笔模式自动显示）；用户核对后点
  "确认修复裂纹" → `POST /cracks/confirm {ids:null}` → 画 21px 宽线并两端 `extend_to_bounds`
  延到画幅边 → 与已有 user_mask 并集（源图坐标系）→ 重跑 inpaint 及下游。
  切到画笔模式会自动打开该图层；`crack_auto=True` 才自动并入掩码（默认关，因为误检虽低但非零）。
- **误检率（负样本 11 张，原生分辨率）**：全部 n=0、被标像素占比 **0.000%**（max/mean），
  低于约定的 0.5% 阈值（超 0.5% 就只提示不自动修）。`pass_min=0.50` 同样 0/11。**注意分辨率敏感**：
  统一缩到 480px 后 old_1024 出现 1 条候选（2.642%，缩放伪影，原生为 0）。
- **正样本集与召回（如实口径）**：旧 6 张带裂纹底片原生 2/6 命中（higginson 斜裂纹 n=1、
  crack_school n=4；其余 4 张是暗线/粗裂口/乳剂脱落，不符合亮脊判据）；
  新增 10 张（SLV *Broken glass 2* 9 张 + RCT bibelots 1 张，来源 `data/demo/crack_pos/SOURCES.md`）
  在统一 480px 口径下 16 正样本自动命中 **3/16（18.8%，recall 上界）**，新样本仅 rct 命中
  （2 条候选压在真实白斜裂纹上）。**"误检 0%" 只是特异性，不是召回**——低召回正是"提示层 +
  用户确认"设计的前提，论文里不能写成"裂纹检测准确率"。
- **阈值敏感性（`scripts/diag_crack_thresholds.py` → `eval/results/crack/thresholds/`）**：
  单变量扫描 `pass_min / sym_point / min_sym / min_run`（固定长边 480px）。主导旋钮是 `pass_min`：
  0.55（默认）pos 3/16、neg_fp 1/11（缩放伪影）、pixmax 2.642%；0.50 → pos 7/16 且 neg_fp 仍 1/11；
  0.45 → pos 8/16 但 neg_fp 3/11、pixmax 7.661%（越过 0.5% 阈值）；0.30 → 10/16 但 neg_fp 5/11、
  pixmax 14.951%。`sym_point` 0.65 → pos 3/16、neg_fp 0/11；`min_sym` ≥0.80 才降到 0/11 但 pos 2/16；
  `min_run` 基本不敏感。默认阈值保持保守不动；0.50 是提示层下一档候选，但新正样本原生分辨率增益
  未验证（原生负样本 11/11 在 0.50 仍 0.000%，旧正样本不变），论文只报曲线不偷改默认。
- **分辨率敏感（限制）**：rct 在 480px 命中 2 条真裂纹、原生 2000×1543 n=0（漏检，35.8s）；
  slv_cr001027 原生 1208×1600 的 1 条候选压在底片边缘（非裂纹）。检测器是在 ~500–700px 调出来的，
  上线前应固定下采样工作分辨率（如长边 640 检测再缩放候选），本轮未做。
- 相关文件：`scripts/diag_crack.py`（原生误检率）、`scripts/diag_crack_thresholds.py`（正样本扫描）、
  `eval/results/crack/thresholds/{summary.md,baseline.*,sweep_*.csv,threshold_sensitivity.png,native_check.txt}`、
  `data/demo/crack_pos/SOURCES.md`。

## 6.7 自动裁边、统一坐标系与一次根因修复

- `_trim_frame` 与 `_auto_crop` 合并到 `stages._canonical_rect(src, params)`——**canonical frame 的
  唯一入口**：预处理最前端一次算出源图坐标下的 `[x0,y0,x1,y1]`，下游（白平衡、划痕掩码、
  裂纹检测、超分 tile、上色、合成、人脸、后处理）全部只认这个矩形切出的 canonical 图。
- **坐标系约定**（`backend/app/geometry.py`）：
  - 源图坐标系 = 上传并 EXIF 校正后的原图，`orig_size`；用户持久输入（画笔掩码、点选 hint）
    **一律存源图坐标**：mask artifact meta 记 `frame:"source"`、整张原图大小，
    hint 在 `orchestrator.add_hints` 里由当前 canonical 坐标加 `crop_rect` 偏移后落库。
  - 消费端统一映射：`canonical_mask_to_source` / `source_mask_to_canonical`（掩码）、
    `canonical_to_source_points` / `source_to_canonical_points`（hint）按**当前** `crop_rect`
    换算进 canonical，再交给各阶段。开/关裁边不再改写已存掩码/hint，也没有 per-consumer 的
    delta 平移补丁；旧 artifact（canonical 帧 + 旧 crop_rect）走兼容分支先放回源图再裁。
  - 顺带修了 composite 的 hint 保护落点：旧代码用 `x / frame.w` 直接除 L_h 宽（scale=2 时
    保护中心偏到半程），现按 `canonical = frame.w / frame.scale` 归一。
- 自动裁边实测：higginson `[20,18,484,673]`（保留 89.6%，顶部白点带切掉）；hessling
  `[34,20,656,871]`（82.3%）；Vilma / c1 / c2 不裁（100%）。`trim_border=False` 默认关；
  `POST /preprocess {trim_border}` 仅变更时 version+1 并重跑。
- 回归测试：`test_trim_frame_finds_top_artifact_band`、`test_user_mask_survives_trim_toggle`、
  `test_source_frame_geometry_mapping_roundtrip`、
  `test_hint_stored_in_source_frame_and_remapped_after_trim`（trim 后 ab 差异峰值落在源图 hint
  按新 crop_rect 换算的位置 ±4 格，且远离旧 canonical 位置）。

## 6.8 SR tile 缓存适用边界与两个代数 bug

- **tile 缓存**：`StoreTileCache`（key=`srtile:1:sha256(tile_uint8+tag)[:24]`，默认 256px tile）；
  `RealESRGANAdapter._run_tiled_real` 与整图 `enhance` 逐像素等价（`max|diff|=0`），
  改 1 个 40×40 区域 → 8 hit/1 miss；stub 单测改 1 个 128px tile → 5 hit/1 miss。
  `LamaAdapter` 真实分支改为只在掩码（含羽化）内取模型输出、掩码外保持原图，消掉 LaMa 整图
  漂移导致的"每次换掩码输入全变"。
- **真实 e2e 边界（higginson）**：v0 自动流程 6/6 tile 命中（wall 8.9s）；"确认修复裂纹"后
  auto 划痕掩码 2.06% 分布在全部 6 个 tile（每 tile 0.77%–4.77%），LaMa 整图重推 → 6 个 tile
  输入都变 → **0/6 命中、sr 35.85s、wall 40.5s**。**"44s→秒级"在确认裂纹这条路径不成立**；
  它只对"inpaint 输出不变"的路径成立（hint 改色只重算 colorize→composite→face→post ≈ 4–5s）。
  要压 40s 只能上 mask 条件化 LaMa（只在掩码邻域推理），是独立课题，不再调缓存。
- **曾试过并否决：增量 inpaint**（只对 `delta = new & ~old` 跑 LaMa）——3/6 命中、回包 21.2s，
  但 delta 在 auto 掩码与裂纹亮脊交叉处被打洞，带内顶帽残留 0.063 vs 完整重跑 0.009，质量不可接受，
  已回退并在 `stage_inpaint` 注释写明；现在永远整图重跑。
- **代数 bug 1（半代产物）**：开关裁边时 sr/colorize 同代切换，composite 可能拿"旧 sr + 新 colorize"
  入队，face 的 `np.concatenate(L_h[...,None], ab_h)` 维度不等（1310 vs 1388）→ stage dead。
  修法：`orchestrator.ANCESTORS`（DAG 传递闭包）+ `advance()` 跳过仍有祖先 pending 的阶段、
  入队后加入 pending；回归 `test_trim_toggle_does_not_mix_generations`。
- **代数 bug 2（裁边后掩码丢失）**：旧掩码按旧 canonical 尺寸存，trim 后 `shape` 不等被静默丢弃
  → 裂纹复现；先以 delta 平移临时修好，本轮改为上面的源图坐标根因修法。
- **浏览器点测顺带修的两个前端 bug**（详见 `eval/results/results.md` §4）：
  1. `.overlay-canvas` 绝对定位在 `.viewer` 上盖住 toolbar/colorbar（真实点击报
     "obscured by another element"）→ 新增 `.stage` 只包画面层；
  2. 前端用 `?v=version` 缓存键时，version 在重算开始就 +1，旧产物锁死在浏览器缓存（裁边后
     画布仍 489×694）→ `task_payload.outputs` 暴露各阶段产物 key，前端图片 URL 改用 `?k=key`
     （`result.png` 用 `result_key`）。
- **浏览器真实点测（stub 后端）**：上传 higginson → 画笔模式橙色候选线/编号压在裂纹上 →
  点"确认修复裂纹"→ v1 done、mask artifact `frame:"source", size:[500,699], from_cracks:[0]` →
  点选 hint 落库源图 `{251,582}` → 勾自动裁边 → `crop_rect=[20,18,484,673]`、画布变 464×655、
  hint 源坐标不变 → 再点画布 → 新 hint `{258,570}`（新 canonical 点 + `[20,18]`）。
  全量单测 **52 passed**。最终真实 e2e（task `ea3bdae56fee45fdb255cadcc1f3caeb`）：v0 done 6.1s →
  confirm v1 done 3.6s（inpaint 2121ms）→ trim v2 done 4.6s（rect [20,18,484,673]，trim 后仍
  cracks n=1，sr 6/6 hit 热缓存）；`demo_higginson/e2e_3_trim.png` 目检裂纹已修干净、顶部白点带消失。

## 7. 评测

```bash
python eval/run_eval.py --images path/to/color_photos --out eval/results
```

输出 PSNR / SSIM / CIEDE2000（均值与 p95）/ 色彩丰富度 / **去色率 `washout`** /
（装了 torch 时）LPIPS，六组：`full`、`no_face`、`no_post`、`sr_first`、`lama_last`、
`hue_single`（强制单峰，与 `full` 只差一个参数）。

`washout` = GT 色度 >12 的像素里，预测被洗到一半以下的比例。单峰色相锁定把红大衣
洗掉的代价不会明显抬高 ΔE₀₀（中性 vs 彩色的 ΔE 也不爆），必须单独看这一列。

语义校验按 GT 当裁判单独报：patch 的 ΔE₀₀>6 记为"这块颜色确实错了"，输出
precision / recall（红色与琥珀色各一档，不合成 F1）。实测（程序生成彩图，2 张）：
precision **0.93 / 0.99**、recall **0.22 / 0.13**（含 near_miss 0.33 / 0.22；后者即琥珀档）——
高精度低召回，正是"提示用户看一眼"该有的形状，不能当判决用。
（这组数字是色度校正后的 GT：`procedural_gt` 的 ab 缩到中位 24，原 38.1 约是真实彩照
6 张的 1.57×，过艳；见 §7.1。）

**琥珀档 = tol4**：`check_patches(..., tol=6, near_tol=4)` —— 红 = `over>6`（判决层），
琥珀 = `over>4`（提示层）。之前是 `tol-3`（即 over>3），放宽到 4 后琥珀更聚焦"差一点"。
tol 6→4→2 的扫描（旧 GT）recall 0.228→0.339→0.458、0.134→0.222→0.335，precision
0.981→0.991、1.00→0.996；默认 tol 仍取 6。

### 7.1 GT 色度核对（`scripts/diag_gt_chroma.py`）

初版 `procedural_gt` 的 LAB 色度中位 **38.1**、C>40 占 36.5%；6 张真实彩照
（`data/demo/ref_color`，户外/人像/街景）中位均值 **24.3**、C>40 占 20.6% → GT 过艳 1.57×。
Vilma 手工材质锚点（a, b, C）：皮肤 (1.7, 8.3, 8.5) / (4.7, 12.9, 13.7)、头发 (13.1, 19.6, 23.6)、
亮部皮草 (−0.3, 0.1, 0.3)、皮草阴影 (2.8, 14.1, 14.4)、暗背景 (10.5, 7.8, 13.1)、
右墙 (0.0, −1.0, 1.0)、右下绿角 (−9.0, 5.3, 10.4)。真实上色结果整体中位色度只有 11.7。
所以 `procedural_gt` 现在把 ab 等比缩到中位 24（L 不变），重跑六组消融（`eval/results/synthetic_natural`）：
washout 从 0.3288/0.3566 降到 **0.1173 / 0.0435**，PSNR 17.3/16.5、ΔE₀₀ 23.6/24.7。
旧 GT 的结果（`eval/results/synthetic`）保留对照，但以 `synthetic_natural` 为准。

### 7.2 strength 目标函数与 0.2 vs 0.85 消融

色斑修复的目标是"观感自然"而非"色度精确"。0.85 会把低置信绿斑沿色相锁定旋到本图主色调
锚点（暖侧）而不是归零——老照片整体偏暖，旋到锚点比中和到 0 更合观感；0.2 恰好把绿斑
中和到 a*=0（`scripts/diag_strength_curve.py`）但丢掉旋转效果。

**论证口径**：0.85 的论证走机理线（a* 曲线 −11.2 → 0 → +15.88 + 色相锁定）；并排图
`demo_web/strength_0.2_vs_0.85.png`（`scripts/strength_ablation.py`，Vilma composite 级）
只用来证明"抑制没破坏整体观感"（ΔE₀₀(0.2 vs 0.85) 均值 1.64 / p95 4.77 / >2 占 34.9%；
全图平均色度 19.38→19.10→18.17），**不能**写成"0.85 优于 0.2"。

### 7.3 消融的显著性口径（`scripts/diag_significance.py`）

- `sr_first`：图级 ΔE₀₀ 差 −0.153 / −0.169（n=2 同向），块级 16×16 配对置换检验只有 51.9%
  的块变好（差>2 占 3.0%）→ 只能写"趋势性"。
- `lama_last`：+0.56 / +0.97，80.0% 的块变差（差>2 占 8.6%），p≈0 → 支持"LaMa 必须在
  DDColor 之前"的正向证据，比 sr_first 更值得写。
- `washout` 绑定基准：仅在 GT 色度 p50≈24 的 `synthetic_natural` 上报告，并以相对 nofix
  的增量为准；旧基准（p50=38.1）的 0.33/0.36 不可跨表对比。
- Vilma 最终色度 p50=11.7（真实彩照 24.3 的一半）是低饱和 + 观感优先的设计结果，不是缺陷。

每组记录：逐阶段耗时与缓存命中率、身份相似度**分布**（min/p25/p50/p75/max，不是均值）、
hint 局部性（hint 前后 ΔE00，半径外 ΔE00>2 像素占比）。结果落盘固定随机种子（11）、
四个 adapter 指纹（mode|model|version|权重哈希）与参数哈希，保证消融可复现。

合成退化流程：彩色 GT → 取 L* 转灰度 → 加划痕与噪声 → 2× 降采样。超分 scale=2 正好回到 GT 尺寸。

MOS 盲评脚手架：

```bash
python eval/mos_survey.py --images <结果图目录> --out eval/mos --raters 18
```

结果图按 `<source>_<variant>.png` 命名；脚本做匿名化与随机排序，生成 `sheet.csv`（1–5 分评分表）
和 `manifest.json`（匿名 ID → source/variant，不随图片发给评审）。15–20 名评审打分后回收统计。

## 8. Docker

```bash
npm --prefix frontend run build
docker compose up --build
```

- `api` + `worker-cpu` 用 `docker/Dockerfile.api`；
- `worker-inpaint / color / sr / face` 各自一个镜像（`Dockerfile.model` 传不同 `MODEL_DEPS`），只消费自己的阶段；
- 四个 GPU worker 共享一块卡，靠数据库 advisory lock 串行，不是并发；
- `web` 用 nginx 托管 `frontend/dist` 并反代 `/api`。

## 9. 已知限制

- 默认 stub **不是**真实修复效果，只保证流程、缓存、接口、坐标映射正确；画质由真实权重决定。
- 自动划痕掩码刻意保守（细、长、高对比），宁可漏检也不误检；大面积破损请用画笔补。
- `identity_proxy` 在没有 ArcFace 时用 LBP 直方图代替，只用于把权重链路跑通；真实身份判定要接 insightface。
- 单卡部署是串行的，吞吐靠队列；多卡需要把 `gpu_slot` 换成按卡分片。
- 颜色置信度是**手工统计量**，不是学习出来的：它能稳定抓住"平坦 / 反向色相 / 无亮度支撑的
  色边"这三类幻觉，但对"语义合理但事实错误"（把呢帽涂成蓝的）无能为力——那种走 §6.4 的语义校验。
  置信度热区按分位裁剪，是"指路"而非"判决"。
- 多峰色相锁定只是让"两个正经颜色"的图不再被单锚点误伤，它不判断哪个颜色是**对的**；
  离群簇要占够 8% 有纹理像素才成立，所以小而鲜艳的物体（口红、胸针）仍可能被并簇。
- 语义校验的模板后端**召回很低**（色度校正 GT 上 recall 0.13–0.22，含琥珀 0.22–0.33；precision 0.93–0.99）：
  它只能判"这个颜色在任何常见材质上都不像"，判不了"这顶帽子不该是蓝的"。要那一步必须上 CLIP
  （`backend=clip`），本机没有 transformers 与权重，代码路径留着但未验证，缺权重时自动退回模板
  并在报告里写明 `backend`。人像材质表按"检测到人脸"启用，室外绿背景人像会把背景判成可疑，
  这是已知假阳性方向。
- 旧 GT 上的去色率 33% **不是**色斑抑制造成的，也不是 `blotch_strength` 的旋钮：
  `scripts/diag_washout.py` 实测 `blotch_fix=False` 时 washout 已是 0.3194、开抑制 0.3288
  （只多做 0.94pt）；该图 `a_ref=28.6` → 死区 18.16 并未塌缩，`hue_opp>0.05` 仅 0.1% 的像素；
  washout 像素抑制前的平均色度 51.1，而 DDColor 输出中位 23.6——主要是**旧 GT 过艳**：
  色度中位 38.1 是真实彩照（6 张，24.3）的 1.57×（§7.1）。GT 的 ab 缩到中位 24 后，
  washout 降到 0.117 / 0.044，说明那 33% 是 GT 口径问题而不是系统缺陷。
  `scripts/diag_strength_curve.py` 把 strength 从 0 扫到 1.0，washout 只从 0.2425 涨到 0.2495
  （+0.70pt），墨绿块 a* 在 0.2 归零、0.3 过冲、0.9 饱和到暖侧锚点（+15.9）——
  strength 不是 washout 的杠杆，默认 0.85 不动，目标函数说明见 §7.2。
- 单峰 vs 多峰消融在 `BC<0.55` 的图上是**空消融**（两组数字完全相同）——这不必藏：它证明多峰
  分支会在 `BC<0.55` 时**自适应退化为单峰、不乱动**，是稳健性卖点。论文口径：报**全体样本的
  BC 分布** + **强双峰子集**（雪景红衣，置信 0.65→0.91）上的增益，比只挑样本更诚实。
- 人脸的肤色修正按 LAB 肤色带取掩码，深色皮肤/浓妆会漏检；发丝判定用 `b−a>8 & L<42`，
  银发、金发会被当成皮肤处理。
- 本机 torch 为 CPU 构建（2.9.1+cpu）。早期版本 big-lama 在该运行时下掩码内会饱和，适配器因此加了
  `_healthy()` 与 TELEA 回退；`scripts/lama_probe.py` 复测（683×900，细划痕 1.6% 掩码）已经正常：
  LaMa PSNR **34.36** / SSIM 0.997 / ΔE₀₀ 1.36，TELEA 26.92 / NS 28.04，掩码扩到 12% 仍健康
  （mean 0.77、std 0.23、`fallback=false`）。所以当前 CPU 路径不再必然回退，但大面积破损的
  质量仍以 GPU 镜像复核为准。
- **GPU 大面积复验（待跑，本机无 GPU）**：`scripts/gpu_lama_probe.sh` —— AutoDL/Colab 上传仓库后
  一条命令，只装 `simple-lama-inpainting`、只构造 `LamaAdapter`（不碰另外三个模型），跑
  `lama_probe.py --big`（约 40% 掩码），产物 `eval/results/lama_gpu_big.json` + `.png`。
  拿不到卡就在论文中如实写"CPU 链路验证通过、大面积复验受限"。
- **裂纹候选召回低且分辨率敏感**：原生 11 负样本误检 0.000%，但正样本（6 旧 + 10 新）在固定
  480px 口径自动命中仅 3/16（旧样本原生 2/6）；SLV 破损底片多为暗裂纹/大块缺失，不是亮脊，
  检不出；rct 底片 480px 命中 2 条真裂纹、原生 2000px 漏检。默认 `crack_auto=False` 只提示不修、
  由用户确认；阈值敏感性曲线与写作用数见 §6.6 与 `eval/results/results.md`。误检率数字必须带
  分辨率口径（原生 0.000% vs 480px 扫描 old_1024 2.642%），不能混用。
- **SR tile 缓存有适用边界**：只对"inpaint 输出不变"的路径有效（hint 改色/改 composite 参数
  ≈4–5s；稀疏局部 mask 编辑可部分命中）；确认裂纹时 auto 掩码散布全部 tile，LaMa 整图重推
  6/6 输入全变 → 0 命中、仍 ~40s（"44s→秒级"不成立）。增量修复因残留 0.063 vs 0.009 质量不达标
  已否决；要压该路径只能上 mask 条件化 LaMa。详见 §6.8 与 `eval/results/results.md` §2。
- 坐标约定：用户掩码与 hint 存源图坐标系（`frame:"source"`），消费端统一用 geometry 的
  `canonical_*`/`source_*` 映射按当前 `crop_rect` 换算；裁边切换时前端本地 hint 点标记会清空
  （服务端 hint 仍有效，直到下一次 replace），如需保留标记可从 payload 取 canonical 坐标重绘。

## 10. 效果图与截图索引

`screenshots/` 收录了开发过程中保存的代表性效果图，按原 demo 目录分组并保留原文件名。

### 10.1 真实权重端到端效果

| 路径 | 内容 |
|---|---|
| `screenshots/demo_real/compare.png` | 蓝衬衫人像：原图 → 修复上色后 |
| `screenshots/demo_real/compare_hint.png` | 同上，加局部点选 hint 后 |
| `screenshots/demo_real/mask_overlay.png` | 自动划痕 / 裂纹掩码叠加 |
| `screenshots/demo/compare.png`、`compare_hint.png` | 旧人像修复前后对比（含 hint 版） |
| `screenshots/demo_hess/compare.png`、`compare_hint.png` | Hessling 1920 年代人像修复前后对比 |
| `screenshots/demo_web/compare3.png` | Vilma 1928：原图 / 修复 / 修复 + hint 三联对比 |
| `screenshots/demo_web/compare_hint.png` | Vilma 修复 + hint 对比 |

![蓝衬衫人像修复前后](screenshots/demo_real/compare.png)

![Vilma 1928：原图 / 修复 / 修复 + hint](screenshots/demo_web/compare3.png)

![Hessling 人像修复前后](screenshots/demo_hess/compare.png)

### 10.2 裂纹候选、画笔补裂纹与自动裁边

| 路径 | 内容 |
|---|---|
| `screenshots/demo_higginson/higginson_3panel.png` | ① 原图（贯穿斜裂纹）② 自动流程 ③ 自动 + 画笔补裂纹 |
| `screenshots/demo_higginson/compare_three.png` | 三联对比 |
| `screenshots/demo_higginson/e2e_2_cracks.png` | 裂纹候选确认后修复（e2e） |
| `screenshots/demo_higginson/e2e_3_trim.png` | 自动裁边 + 裂纹修复（e2e） |

![higginson 三联图](screenshots/demo_higginson/higginson_3panel.png)

### 10.3 颜色置信度、色斑抑制与语义校验

| 路径 | 内容 |
|---|---|
| `screenshots/demo_web/overlay_conf.png` | 颜色置信度热区叠加（暖红 = 不可信） |
| `screenshots/demo_web/confidence.png` | 置信度热区本身 |
| `screenshots/demo_web/semantic_composite.png` | 语义颜色校验（composite 阶段，红 / 琥珀框） |
| `screenshots/demo_web/semantic_final.png` | 语义颜色校验（最终图） |
| `screenshots/demo_web/strength_0.2_vs_0.85.png` | 色斑抑制强度 0.2 vs 0.85 并排对比 |

![颜色置信度热区](screenshots/demo_web/overlay_conf.png)

### 10.4 评测图表

| 路径 | 内容 |
|---|---|
| `screenshots/eval/threshold_sensitivity.png` | 裂纹候选阈值敏感性曲线 |
| `eval/results/results.md` | 裂纹 / 裁边 / SR tile 缓存的实测与写作口径 |
| `eval/results/results.json` | 消融评测原始结果 |
| `eval/results/synthetic_natural/results.md` | 色度校正 GT 上的六组消融结果 |
| `eval/results/crack/thresholds/summary.md` | 阈值单变量扫描汇总 |