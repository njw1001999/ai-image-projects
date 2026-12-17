| image | variant | psnr | ssim | de00_mean | de00_p95 | colorfulness | washout |
|---|---|---|---|---|---|---|---|
| hessling | full | 15.979 | 0.6131 | 14.766 | 33.675 | 0.0988 | 0.0 |
| hessling | no_face | 15.979 | 0.6131 | 14.766 | 33.675 | 0.0988 | 0.0 |
| hessling | no_post | 15.979 | 0.6131 | 14.766 | 33.675 | 0.0988 | 0.0 |
| hessling | sr_first | 15.955 | 0.6076 | 14.778 | 33.722 | 0.0991 | 0.0 |
| hessling | lama_last | 15.99 | 0.6124 | 14.765 | 33.639 | 0.0986 | 0.0 |
| hessling | hue_single | 15.979 | 0.6131 | 14.766 | 33.675 | 0.0988 | 0.0 |

---

# 裂纹候选 / 自动裁边 / SR tile 缓存：实测与写作口径（2026-12-16）

本文件此前只存 Vilma 残留表；本节起记录"修复增强"这一轮的数字与结论，论文/答辩可直接引用。
配套：`eval/results/crack/thresholds/`（扫描 CSV / 曲线 / 基线 JSON / native 核对）、
`data/demo/crack_pos/SOURCES.md`（新增正样本来源）。

## 1. 裂纹候选分支（`backend/app/cracks.py`）

### 1.1 算法与默认阈值

在 canonical（裁边后的预处理图）的白平衡版本 `wb` 上跑，纯几何 + 剖面统计，不学颜色：

`L×2.55 → 11×11 椭圆核白顶帽(thr 6.0) → 去四周 border=max(10, 0.025×短边) → HoughLinesP(minLineLength 0.15×短边, maxLineGap 0.05×短边) → 按 theta/rho 聚类并用 _same_line 去重 → ±5px 带内 PCA 精修 → 每 2px 采样的剖面判据`：

- 法向 ±3.5px 内白顶帽峰对齐；两侧 ±4px 亮度落差 `cl, cr ≥ 4`，对称度 `sym = min/max ≥ 0.50`；
- 脊线饱和度 `≤ 0.35`、跨度 `≥ 0.30×短边`、`straight_rms ≤ 2.5`；
- `pass_ratio ≥ 0.55`、`run_ratio ≥ 0.15`、`sym` 中位 `≥ 0.72`；
- 候选线画成 **21px 宽** 并沿方向 `extend_to_bounds` 延到画幅边（裂纹常被边框裁断）；
  离线扫宽带内残留在 13/17/21/25px = 0.0173 / 0.0114 / 0.0040 / 0.0027 → 取 21。
- **默认 `crack_auto=False`**：只进提示层（前端橙色叠加图层"疑似裂纹 (N)"），用户点
  "确认修复裂纹"（`POST /cracks/confirm {ids:null|[int]}`）才并入 user_mask 重跑；
  `crack_auto=True` 才会自动并入。阈值参数可被 `detect_cracks(..., min_pass=, sym_point=, ...)`
  显式覆盖，仅供 `scripts/diag_crack_thresholds.py` 做敏感性分析，生产不传。

### 1.2 误检率（负样本 11 张，原生分辨率，`scripts/diag_crack.py` / `scripts/diag_crack_native.py`）

负样本：Vilma、Hessling、t1、c1–c6、old.png、old_1024.png（11 张，均无裂纹）。

| 阈值 | 误报图像 | 最大被标像素占比 | mean |
|---|---|---|---|
| 默认（sym_point 0.50 / pass_min 0.55 / min_sym 0.72 / min_run 0.15） | 0/11 | 0.000% | 0.000% |
| pass_min=0.50 | 0/11 | 0.000% | 0.000% |

误检率口径 = 负样本上被标成候选的像素占比最大值；约定 **>0.5% 就只提示不自动修**。
原生分辨率下为 0.000%。**注意分辨率敏感**：把同一批图缩到长边 480px 后，old_1024 出现
1 条候选（2.642% 像素），说明检测器在缩放后特征会变（见 §1.4）。

### 1.3 正样本集（6 旧 + 10 新）与召回

- 旧正样本（6）：`demo_higginson/before.png`、`data/demo/crack/crack_{school,lindt,paphian,plate,acsinte}.jpg`。
  原生分辨率实测：**2/6 图命中** —— higginson n=1（斜裂纹，span_ratio 1.031、pass 0.871、sym 0.925）、
  crack_school n=4（去重后）；其余 4 张是暗线/粗黑裂口/乳剂大面积脱落，不符合"低饱和亮脊"判据 → n=0。
  `pass_min=0.50` 下结果相同（仍 2/6）。
- 新正样本（10，`data/demo/crack_pos/`，来源 `SOURCES.md`）：SLV *Broken glass 2* 系列 9 张
  （cr001027 / cr004188 / cr004221 / cr004230 / cr004249 / cr004259 / cr004266 / cr004271 / cr004272）
  + Royal Collection Trust bibelots 带一条贯穿斜裂纹底片 1 张（rct_bibelots_crack）。
- **统一缩到长边 480px 的同口径评测**（16 正 / 11 负，`scripts/diag_crack_thresholds.py`）：
  - 默认阈值：正样本自动命中 **3/16（18.8%，recall 上界）** = higginson n=2、crack_school n=1、
    rct_bibelots_crack n=2；候选总数 5。rct 两条候选目检压在白斜裂纹上（真实命中）。
  - 新 10 张里只有 rct_bibelots_crack 命中（2 条候选，pass 0.94 / sym 0.95）；9 张 SLV 破损底片 n=0
    —— 它们的损伤是暗裂纹、大块缺失、乳剂剥落，不是"亮、细、直、两侧对称"的裂脊。
  - 负样本该 480 口径下有 1/11 误报（old_1024，2.642%，缩放伪影；原生为 0）。
- **结论（必须如实写）**：`误检 0%` 只是 11 张负样本上的**特异性**，不是召回；正样本自动命中率
  只有 **3/16（固定 480 口径）/ 2/6（旧样本原生）**，召回低是这套"只提示、用户确认"设计的前提，
  不能写成"裂纹检测准确率 X%"。

### 1.4 阈值敏感性曲线（`eval/results/crack/thresholds/`）

扫描口径：所有图统一缩到长边 480px（否则 35 组×27 张过慢；SLV 原图最大 4006×5326）。
`pos_hit` = ≥1 候选的正样本数（recall 上界，未判别候选是否真压在裂纹上）；`neg_fp_img` = 误报图像数；
`neg_fp_pix_max` = 负样本被标像素占比最大值（阈值 0.5% 的误检口径）。

| 扫描 | 默认 | 默认处 | 主要趋势 |
|---|---|---|---|
| `pass_min` | 0.55 | pos 3/16，neg_fp 1/11，pixmax 2.642% | **主导旋钮且是悬崖**：0.50 → pos **7/16**，neg_fp 仍 1/11、pixmax 2.642%；0.45 → pos 8/16 但 neg_fp **3/11**、pixmax **7.661%**；0.30 → pos 10/16 但 neg_fp 5/11、pixmax 14.951%。升到 0.65/0.70 命中不增（3/16） |
| `sym_point` | 0.50 | 同上 | 0.40 → pos 6/16、neg_fp 1/11；0.35 → pos 5/16、neg_fp 2/11、pixmax 6.737%；0.65 → pos 3/16、neg_fp **0/11**；0.70 → pos 2/16、neg_fp 0/11 |
| `min_sym` | 0.72 | 同上 | 0.50–0.60 → pos 4/16、neg_fp 1/11；0.65–0.75 → pos 3/16；0.80+ → pos 2/16、neg_fp 0/11 |
| `min_run` | 0.15 | 同上 | 0.05–0.35 全程 pos 3/16、neg_fp 1/11，不敏感 |

**写作/选参口径**：

- 默认 `sym_point=0.50 / pass_min=0.55 / min_sym=0.72 / min_run=0.15` 保持不动（保守提示层）。
- 曲线显示 `pass_min` 在 0.55→0.50 处把自动命中从 3/16 提到 7/16 而不增加 480 口径误报；
  `0.45` 以下误检像素立刻越过 0.5% 阈值。因此 **0.50 是"提示层"可考虑的下一档候选阈值**，
  但新正样本在原生分辨率的增益尚未验证（原生只核对了负样本与旧正样本：两者 pass_min=0.50 均不变），
  论文中只报曲线与这一观察，不偷偷改默认值。
- **分辨率敏感性（重要限制）**：rct_bibelots_crack 在 480px 下命中 2 条真裂纹，在原生 2000×1543
  下 n=0（漏检，耗时 35.8s）；slv_cr001027 原生 1208×1600 下出 1 条候选但压在底片边缘/装裱带
  （非裂纹）。检测器目前是在 ~500–700px 调出来的，真正上线需要固定一个下采样工作分辨率
  （如长边 640 检测再把候选缩回）——这是下一步，不在本轮范围。
- 误检率数字必须带分辨率说明：原生 11 负样本 0.000%；480px 扫描口径下 old_1024 为 2.642%
  （缩放引入），两者不可混用。

## 2. SR tile 缓存：适用边界与"40s 路径"

- 实现：`StoreTileCache`（key=`srtile:1:sha256(tile_uint8+tag)[:24]`），`RealESRGANAdapter._run_tiled_real`
  按 256px tile 分块、和整图 `enhance` 逐像素等价（diag `max|diff|=0`；warm 9 tile 0.059s；
  改 1 个 40×40 区域 → 8 hit / 1 miss）。
- 修过的漂移：`LamaAdapter.run` 真实分支原来返回整图，掩码外像素有微漂移，导致每次换掩码 inpaint
  输出全域变化、tile 全 miss；现在只在掩码（含羽化 `soft=GaussianBlur`）内取模型输出、掩码外保持原图。
- **真实 e2e（higginson，`scripts/demo_e2e_cracks.py`）**：
  - v0 自动流程：6/6 tile 命中（同代 inpaint 输出已有缓存），wall 8.9–9.1s；
  - "确认修复裂纹"：LaMa 整图重推后，auto 划痕掩码 2.06% 分布在全部 6 个 tile
    （每 tile 0.77%–4.77% 的掩码像素）→ 6 个 tile 输入都变 → **0/6 命中，sr 35.85s，wall 40.5s**
    （与冷跑同量级）。**因此"44s→秒级"在确认裂纹这条路径上不成立，不能声称成立。**
  - "hint 修改"路径（不改 inpaint/sr 输入，整阶段缓存命中）：只重算 colorize→composite→face→post
    ≈ 4–5s；stub 下"改 1 个 128px tile"的局部掩码编辑可 5 hit / 1 miss。
- **已否决：增量 inpaint**（旧 inpaint 输出为底，只对新增 `delta=(new & ~old)` 跑 LaMa）：
  确有 3/6 tile 命中、confirm 回包 wall 21.2s（sr 16.6s），但 delta 掩码在 auto 划痕掩码与裂纹亮脊
  交叉处被打洞，软融合在洞缘退回底图亮脊：带内 top-hat>12 残留 **0.063** vs 完整重跑 **0.009**
  （离线 A/B/C：A 增量 0.063、B auto|line21 0.021、C auto|dil(ext line21) 0.009；带羽化
  W=21/25/29/33 均 0.0）。质量不可接受，已回退；`stage_inpaint` 永远整图重跑。
- **结论**：tile 缓存的收益边界是"inpaint 输出不变"的路径（hint 改色、只改 composite 参数、
  局部稀疏掩码且该 tile 输入未变）；"确认裂纹"会改变 inpaint 输出，只要 auto 掩码覆盖所有 tile
  就天然全 miss。要压 40s 只能上 **mask 条件化的 LaMa（只在掩码邻域推理）**，属于独立课题，
  不再动缓存。

## 3. 本轮修掉的两个代数 bug（论文可写"工程稳健性"）

1. **半代产物（orchestrator）**：开关自动裁边时 sr、colorize 两路同时换代；先完成的支路会让
   composite 用"旧 sr + 新 colorize"算出合法 key 入队，随后 face 拿到旧 sr 的 L_h(1310) 与新
   composite 的 ab_h(1388)，`np.concatenate` 维度不等 → stage dead → 任务 failed。
   修法：`orchestrator.ANCESTORS`（DAG 递归传递闭包）+ `advance()` 开头查 pending
   （queued/running）阶段集合，任一祖先 pending 就跳过该阶段，入队后把 stage 加进 pending。
   回归测试 `test_trim_toggle_does_not_mix_generations`（composite 恰好重算 2 次、无 dead）。
2. **裁边后用户掩码丢失**：掩码/提示原来存"当时那一代 canonical"坐标，trim 改变 canonical 尺寸后
   `shape` 不等被静默丢弃 → `e2e_3_trim.png` 裂纹复现。上一版用手写 delta 平移补丁修好；
   本轮改成**根因修复**：用户掩码与 hint 一律存**源图坐标系**（`frame="source"`，整张原图尺寸），
   消费端（inpaint/colorize/composite）用 `geometry.py` 的同一组函数按当前 `crop_rect` 换算：
   - `canonical_mask_to_source` / `source_mask_to_canonical`（掩码）
   - `canonical_to_source_points` / `source_to_canonical_points`（hint）
   - `preprocess._canonical_rect` 是 canonical frame 的唯一入口：`auto_crop → 可选 _trim_frame`，
     一次算出源图上的 `[x0,y0,x1,y1]`；所有阶段只在 canonical 工作。
   - 旧 artifact 兼容：有旧 `crop_rect` 的 canonical 掩码先放回源图再裁到新 canonical；
     无 `crop_rect` 且形状相同则当 canonical 用。`hints` 入参仍是当前 canonical 画布坐标，
     服务端在 `orchestrator.add_hints` 内转源图坐标落库。
   - 附带修了 composite 的 hint 保护落点：旧代码 `x / frame.w` 直接除 L_h 宽（scale=2 时把
     hint 保护半径打到半程），现按 `canonical = frame.w / frame.scale` 归一。
   - 测试：`test_user_mask_survives_trim_toggle`、`test_source_frame_geometry_mapping_roundtrip`、
     `test_hint_stored_in_source_frame_and_remapped_after_trim`（trim 后 ab 差异峰值落在
     源图 hint 按新 crop_rect 换算的 canonical 位置 ±4 格，且远离旧 canonical 位置）。

## 4. 真实浏览器点测（`http://127.0.0.1:5173`，stub 后端，Playwright/built-in browser）

流程：上传 `data/demo/web/higginson.jpg` → 开始修复 → 切"画笔修复"。

- 目检：橙色候选线与编号"1"准确压在斜裂纹上；"疑似裂纹 (1)"自动勾选、图层 img 存在、
  "确认修复裂纹"按钮可点。
- 点"确认修复裂纹" → 版本 v0→v1、7/7 done；查 DB：mask artifact meta =
  `{size:[500,699], frame:'source', from_cracks:[0], crop_rect:[0,0,489,694]}`。
- 切"点选上色"点画布 → 版本 v1→v2，hint 落库 `{x:251,y:582}`（= canonical + 当时代 crop_rect 原点）。
- 勾"自动裁边" → 版本 v3、`crop_rect=[20,18,484,673]`、hint 源坐标不变；
  画布 img 变成 464×655（= 裁边后 canonical），result 928×1310。
- 裁边后再点画布 → 版本 v4，新 hint 落库 `{x:258,y:570}`（= 新 canonical 点 + 新 crop_rect 偏移 [20,18]），
  `hints` 列表被替换为 1 条（本地旧画布坐标已在切裁边时清空）。
- 本轮浏览器点测额外抓到并修掉两个前端 bug：
  1. **overlay canvas 盖住控制条**：`after && mode !== 'view'` 时 `BrushCanvas.overlay-canvas` 绝对定位
     在 `.viewer`（含 toolbar/colorbar）上，canvas 高度 999px 盖住"确认修复裂纹"等按钮，真实点击报
     "obscured by another element"。修法：新增 `.stage`（position:relative）只包画面层
     （CompareSlider / BrushCanvas / 叠加图层），toolbar/colorbar 移到 `.stage` 外。
  2. **version 当缓存键拿不到新图**：`before` 用 `?v=${t.version}`，而 version 在重算开始就 +1，
     前端在旧产物仍 marked done 时用新 version 请求了旧 `original.png` 并被浏览器缓存，
     裁边后画布仍是 489×694。修法：`task_payload` 增加 `outputs: {stage: output_key}`，
     前端所有图 URL 改用 `?k=<artifact key>`（内容哈希），`result.png` 用 `result_key`。
- 局限：浏览器点测在 stub 模式验证交互与缓存键（真实权重 e2e 由 `demo_e2e_cracks.py` 覆盖）；
  未在浏览器里再跑真实模型（耗时 ~2 分钟且与 UI 无关）。

## 5. 测试与复验

- 全量 `pytest tests -q`（PHOTO_REAL=0）：**52 passed**（新增 geometry roundtrip、hint 跨裁边重映射）。
- 最终真实 e2e（`PHOTO_REAL=1 python scripts/demo_e2e_cracks.py`，task `ea3bdae56fee45fdb255cadcc1f3caeb`）：
  v0 state=done 6.1s（inpaint 2442ms、sr 321ms、colorize 1845ms、composite 345ms、face 285ms、post 745ms；
  sr_tiles 6/6 hit，热缓存）；cracks n=1 `[[475,430],[38,681]]`（span 1.031 / pass 0.871 / sym 0.925）。
  confirm → v1 done 3.6s（sr 6/6 hit，inpaint 2121ms）。
  trim on → v2 done 4.6s，rect `[20,18,484,673]`，trim 后 cracks n=1 `[[448,415],[58,642]]`
  （span 0.974 / pass 0.821 / sym 0.926），sr_tiles 6/6 hit。
  产物 `demo_higginson/e2e_3_trim.png` 目检：顶部白点带已裁掉、斜裂纹修干净（不再复现）。
  注：热缓存 6/6 hit 是因为同内容输入在之前消融/调试里已写过 tile cache；冷跑（换图或新内容）
  confirm 后 0/6 hit、~40s 的实测见 `demo_e2e_cracks.py` 前几轮记录（本文件 §2）。

## 6. 未决 / 限制

- 裂纹分支召回低且分辨率敏感（§1.3–1.4）；正样本集 16 张偏小，SLV 破损底片多为暗裂纹/大块缺失。
- 阈值敏感性扫描为了速度统一缩到长边 480px；原生分辨率只核对了负样本 11 张与旧正样本 6 张
  （默认与 pass_min=0.50 都为负 0/11、旧正 2/6）。
- hint 本地状态在裁边切换时清空（服务端 source hint 仍有效，直到下一次 replace）；若希望 UI 保留
  已点 hint 的标记，后续可让前端从 payload 拉取 canonical 化坐标重绘（本轮未做）。
- GPU 大面积复验（40%+ 掩码）仍是唯一外部依赖，未拿到卡则在论文中如实写"CPU 链路验证通过、
  大面积复验受限"。
- 40s 确认裂纹路径未压（整图 LaMa 重推天然使 tile 缓存全 miss）；增量修复已否决，要压只能上
  mask 条件化 LaMa。