// PAVAS paper presentation: Hacker's Deliverables deck (English slides, Chinese speaker notes)
const fs = require('fs');
const path = require('path');
const pptxgen = require('pptxgenjs');
const SK = '/home/shangjung/.claude/skills/synced/a8bc28ac-833c-420b-a312-5e201f55206f_fd5265ce-3a52-4aa1-9fd7-251da3da7251/pptx';
const { applyTheme } = require(SK + '/scripts/apply_theme.js');

const HOME = '/home/shangjung/Documents/PAVAS_hacker_demo';
const AB = HOME + '/videos_AB', VC = HOME + '/videos_C';
const IMG = path.join(__dirname, '..', 'deck');
const OUT = HOME + '/PAVAS_hacker_deliverables.pptx';

const THEME = {
  name: 'PAVAS Hacker',
  headFontFace: 'Calibri', bodyFontFace: 'Calibri',
  colors: {
    dk1: '191919', lt1: 'FFFFFF', dk2: '5F6670', lt2: 'F2F3F5',
    accent1: '257DE0', accent2: 'D9531E', accent3: '0E7C86', accent4: 'C98A00',
    accent5: '6B7280', accent6: 'E6E8EC', hlink: '257DE0', folHlink: '6A4CE2',
  },
};
const HX = THEME.colors;

const pres = new pptxgen();
pres.layout = 'LAYOUT_WIDE'; // 13.333 x 7.5
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "PAVAS: Hacker's Deliverables";
const C = pres.SchemeColor;
const W = 13.333, H = 7.5, MX = 0.6;

// ---------- layouts ----------
pres.defineSlideMaster({
  title: 'TITLE',
  background: { color: 'FFFFFF' },
  objects: [
    { placeholder: { options: { name: 'title', type: 'title', x: MX, y: 2.2, w: 12.1, h: 1.4, fontSize: 54, bold: true,
      color: C.text1, valign: 'bottom', align: 'left', margin: 0 }, text: '' } },
    { placeholder: { options: { name: 'body', type: 'body', x: MX, y: 3.75, w: 12.1, h: 1.6, fontSize: 20,
      color: C.text2, valign: 'top', align: 'left', margin: 0 }, text: '' } },
  ],
});
pres.defineSlideMaster({
  title: 'CONTENT',
  background: { color: 'FFFFFF' },
  margin: [0.5, 0.6, 0.5, 0.6],
  objects: [
    { placeholder: { options: { name: 'title', type: 'title', x: MX, y: 0.35, w: 12.1, h: 0.85, fontSize: 32, bold: true,
      color: C.text1, valign: 'middle', align: 'left', margin: 0 }, text: '' } },
    { text: { text: "PAVAS · Hacker's Deliverables", options: { x: MX, y: 7.05, w: 6, h: 0.3, fontSize: 10,
      color: C.text2, margin: 0 } } },
  ],
  slideNumber: { x: 12.2, y: 7.05, w: 0.6, h: 0.3, fontSize: 10, color: '5F6670', align: 'right' },
});

// ---------- helpers ----------
const b64 = (p) => 'data:image/png;base64,' + fs.readFileSync(p).toString('base64');
let oid = 0;
const name = (s) => `${s}_${++oid}`;

function card(slide, x, y, w, h, opts = {}) {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.12, fill: { color: opts.fill || C.background2 },
    line: { color: opts.fill || C.background2, width: 0 }, objectName: name('card') });
}
function pill(slide, x, y, label, color) {
  slide.addShape(pres.shapes.OVAL, { x, y, w: 0.5, h: 0.5, fill: { color }, line: { color, width: 0 }, objectName: name('pill') });
  slide.addText(label, { x, y, w: 0.5, h: 0.5, fontSize: 18, bold: true, color: C.background1, align: 'center', valign: 'middle',
    margin: 0, isTextBox: true, objectName: name('pill_t') });
}
function text(slide, t, o) {
  slide.addText(t, Object.assign({ isTextBox: true, margin: 0, color: C.text1, fontSize: 16, valign: 'top',
    objectName: name('txt') }, o));
}
function video(slide, file, cover, x, y, w, caption) {
  const h = w * 9 / 16;
  slide.addMedia({ type: 'video', path: file, cover: b64(cover), x, y, w, h, objectName: name('video') });
  if (caption) text(slide, caption, { x, y: y + h + 0.08, w, h: 0.3, fontSize: 12, color: C.text2 });
  return h;
}
function stat(slide, x, y, w, big, label, color) {
  text(slide, big, { x, y, w, h: 0.85, fontSize: 48, bold: true, color: color || C.accent2, valign: 'bottom' });
  text(slide, label, { x, y: y + 0.9, w, h: 0.7, fontSize: 14, color: C.text2 });
}
function content(title, notes) {
  const s = pres.addSlide({ masterName: 'CONTENT', sectionTitle: curSection });
  s.addText(title, { placeholder: 'title' });
  s.addNotes(notes);
  return s;
}
let curSection = '';
function section(t) { curSection = t; pres.addSection({ title: t }); }

// ================= 1. Title =================
section('Intro');
{
  const s = pres.addSlide({ masterName: 'TITLE', sectionTitle: curSection });
  s.addText('Hacking PAVAS', { placeholder: 'title' });
  s.addText([
    { text: "Hacker's Deliverables · ", options: { color: C.text1 } },
    { text: 'Physics-Aware Video-to-Audio Synthesis (CVPR 2026 Oral)', options: { breakLine: true } },
    { text: 'Own data  ×  PPE visualization  ×  physics knobs', options: { color: C.accent2 } },
  ], { placeholder: 'body' });
  s.addNotes('大家好，這部分是我們的 Hacker\'s Deliverables。我們不只把官方 README 跑一遍，而是做了三件事：' +
    '第一，把 PAVAS 拿到論文和訓練集都沒看過的影片上跑；第二，把 PAVAS 的物理參數估計器 PPE 到底「看到」什麼畫出來；' +
    '第三，直接轉 PAVAS 的物理旋鈕，看質量跟速度到底有沒有在控制聲音。');
}

// ================= 2. What we did =================
{
  const s = content('What we did', '我們的工作分成 A、B、C 三塊。A 是用自己挑的資料跑，PhyAV-Sound 16 段加上 Greatest Hits 9 段，' +
    '都不在訓練集裡。B 是視覺化 PPE 的輸出，包括 segmentation mask、質心軌跡、VLM 估的質量和 CUT3R 算的速度，並跟生成的聲音頻譜同步播放。' +
    'C 是在推論時直接把質量、速度乘上倍率，量化聲音變了多少。另外要先說明：官方沒有釋出 checkpoint，所以我們用的是自己從 MMAudio 重新訓練的 PAVAS。');
  const items = [
    ['A', C.accent1, 'Run it on unseen videos', 'PhyAV-Sound (16 clips) + Greatest Hits (9 clips) — none in the training set'],
    ['B', C.accent3, 'Visualize what PPE sees', 'Masks, centroid track, VLM mass and CUT3R speed, synced with the generated spectrograms'],
    ['C', C.accent2, 'Turn the physics knobs', 'Scale mass / velocity at inference and measure how much the audio changes'],
  ];
  const cw = 3.85, gap = 0.27, y = 1.6, ch = 3.9;
  items.forEach(([k, col, h, d], i) => {
    const x = MX + i * (cw + gap);
    card(s, x, y, cw, ch);
    pill(s, x + 0.35, y + 0.4, k, col);
    text(s, h, { x: x + 0.35, y: y + 1.15, w: cw - 0.7, h: 0.9, fontSize: 22, bold: true });
    text(s, d, { x: x + 0.35, y: y + 2.1, w: cw - 0.7, h: 1.5, fontSize: 15, color: C.text2 });
  });
  card(s, MX, 5.85, 12.1, 0.8, { fill: C.accent6 });
  text(s, [
    { text: 'Model: ', options: { bold: true } },
    { text: 'PAVAS re-trained by us from MMAudio on 8,540 VGGSound clips (10 impact + 10 other classes) — no official checkpoint is released', options: {} },
  ], { x: MX + 0.35, y: 5.85, w: 11.4, h: 0.8, fontSize: 15, valign: 'middle' });
}

// ================= 3. Getting it to run =================
section('Setup');
{
  const s = content('Getting it to run: no checkpoint, five models deep',
    '要跑 PAVAS，光是前處理就要串五個模型：Florence-2 偵測物體、SAM2 做 segmentation、CUT3R 重建 3D 算質心速度、' +
    'Qwen2.5-VL 估質量，最後才進到以 MMAudio 為骨幹、加上物理 Δ-modulation 的 PAVAS。' +
    '官方沒有釋出權重，所以我們自己在 VGGSound 的 impact 子集上重新 fine-tune。過程中踩到的坑包括：' +
    'Florence-2 以 20 格為一段做偵測，第一格沒偵測到時整段會被丟掉；中斷後重跑會把已完成的 VLM discovery 清掉；' +
    '還有評估用的 memmap 是用位置索引的，不能只改 TSV 來取子集，所以我們寫了 make_sub.py 直接切 TensorDict。');
  const steps = [
    ['Florence-2', 'detect moving objects'], ['SAM2', 'track masks'], ['CUT3R', '3D centroid → speed'],
    ['Qwen2.5-VL', 'estimate mass (kg)'], ['PAVAS', 'MMAudio + physics Δ-modulation'],
  ];
  const bw = 2.18, gap = 0.3, y = 1.6;
  steps.forEach(([t, d], i) => {
    const x = MX + i * (bw + gap);
    card(s, x, y, bw, 1.4, { fill: i === 4 ? C.accent1 : C.background2 });
    text(s, t, { x: x + 0.2, y: y + 0.22, w: bw - 0.4, h: 0.45, fontSize: 19, bold: true, color: i === 4 ? C.background1 : C.text1 });
    text(s, d, { x: x + 0.2, y: y + 0.7, w: bw - 0.4, h: 0.6, fontSize: 13, color: i === 4 ? C.background1 : C.text2 });
    if (i < 4) s.addShape(pres.shapes.RIGHT_ARROW, { x: x + bw + 0.05, y: y + 0.55, w: 0.2, h: 0.3, fill: { color: C.text2 },
      line: { color: C.text2, width: 0 }, objectName: name('arrow') });
  });
  const pits = [
    ['No weights released', 'Fine-tuned from MMAudio on our own VGGSound subset: 10 impact + 10 other classes, 8,540 clips after PPE'],
    ['Florence-2 chunks of 20 frames', 'No box on a chunk’s first frame → the clip’s masks come out incomplete and the clip is dropped'],
    ['Positional memmaps', 'Eval features are indexed by row: filtering the TSV breaks alignment, so make_sub.py slices the TensorDict'],
  ];
  const pw = 3.85, pg = 0.27, py = 3.5, ph = 2.95;
  pits.forEach(([t, d], i) => {
    const x = MX + i * (pw + pg);
    card(s, x, py, pw, ph, { fill: C.accent6 });
    text(s, 'PITFALL ' + (i + 1), { x: x + 0.35, y: py + 0.3, w: pw - 0.7, h: 0.3, fontSize: 12, bold: true, color: C.accent2, charSpacing: 2 });
    text(s, t, { x: x + 0.35, y: py + 0.7, w: pw - 0.7, h: 0.8, fontSize: 20, bold: true });
    text(s, d, { x: x + 0.35, y: py + 1.55, w: pw - 0.7, h: 1.3, fontSize: 14, color: C.text2 });
  });
}

// ================= 4. Init bug =================
{
  const s = content('The bug that silenced the physics branch',
    '這是我們踩到最關鍵的坑。PAVAS 的物理分支 AdaLNMixer 原本設計成 zero-init，一開始對模型沒有影響，再慢慢學。' +
    '但 MMAudio 的 initialize_weights 會對所有 nn.Linear 做 xavier 初始化，而且是在 AdaLNMixer 建好之後才跑，' +
    '結果把 zero-init 蓋掉了；後面只把原本 DiT block 的 adaLN 層補歸零，物理分支沒有補。' +
    '所以物理分支從第 0 步就在注入隨機雜訊，訓練只好一直把 gate α 壓小，從 0.05 掉到 0.009。' +
    '我們的修正是在初始化後把所有 AdaLNMixer 的輸出層重新歸零，並把 α 設成 1。這是 released code 的行為，不代表作者原本訓練時也有這個問題。');
  const code1 = [
    '# MMAudio networks.py — runs AFTER the physics blocks are built',
    'def initialize_weights(self):',
    '    def _basic_init(m):',
    '        if isinstance(m, nn.Linear):',
    '            nn.init.xavier_uniform_(m.weight)  # AdaLNMixer too!',
    '    self.apply(_basic_init)',
    '    # re-zeroes adaLN_modulation of the DiT blocks ...',
    '    # ... but not the physics mixers (adaLN_modulation_m / _v)',
  ].join('\n');
  const code2 = [
    '+ if delta_init.zero:',
    '+     for mod in self.modules():',
    '+         if isinstance(mod, AdaLNMixer):',
    '+             nn.init.zeros_(mod.proj[-1].weight)',
    '+             nn.init.zeros_(mod.proj[-1].bias)',
    '+     alpha_m = alpha_v = 1.0',
  ].join('\n');
  card(s, MX, 1.5, 7.6, 2.95);
  text(s, code1, { x: MX + 0.3, y: 1.7, w: 7.1, h: 2.6, fontFace: 'Courier New', fontSize: 13, color: C.text1 });
  card(s, MX, 4.65, 7.6, 2.1, { fill: C.accent6 });
  text(s, code2, { x: MX + 0.3, y: 4.85, w: 7.1, h: 1.8, fontFace: 'Courier New', fontSize: 13, color: C.accent3 });
  const rx = 8.6;
  text(s, 'Effect before the fix', { x: rx, y: 1.6, w: 4.1, h: 0.4, fontSize: 16, bold: true, color: C.text2 });
  stat(s, rx, 2.0, 4.1, '0.05 → 0.009', 'physics gate α after 2k steps: training learns to shut the noisy branch', C.accent2);
  text(s, 'After the fix', { x: rx, y: 4.15, w: 4.1, h: 0.4, fontSize: 16, bold: true, color: C.text2 });
  text(s, 'Zero-initialised mixers, α = 1: the branch starts with no effect and only grows where it helps (adaLN-Zero). All results in this talk use this fixed model.',
    { x: rx, y: 4.6, w: 4.1, h: 2.0, fontSize: 15 });
}

// ================= 5. Data =================
section('A · Unseen data');
{
  const s = content('A · Data the model has never seen',
    '我們用的資料都不在訓練集裡。左邊是 PhyAV-Sound-11K，它的特色是成對控制變因：同一個物體輕放對上用力摔、空的對上裝滿、小的對上大的，' +
    '真實錄音裡兩者的音量差平均有 13 dB，很適合檢查模型有沒有「聽懂」物理。右邊是 Greatest Hits，用鼓棒敲各種材質，而且有人工標註的敲擊時間點，' +
    '我們挑了金屬、木頭、玻璃、水、葉子、布、陶瓷和石頭。');
  const imgs = [
    ['raw_pa_m01_c03_t08_s02_g008_b_2352', 'Bottle: dropped vs placed'],
    ['raw_pa_m01_c02_t04_s02_g002_b_5908', 'Box: small vs large'],
    ['raw_pa_m01_c01_t02_s02_g041_b_0533', 'Tissue pack: empty vs full'],
    ['raw_gh_glass', 'Glass'], ['raw_gh_water', 'Water'], ['raw_gh_leaf', 'Leaves'],
  ];
  const iw = 2.75, ih = iw * 9 / 16, gx = 0.2;
  text(s, 'PhyAV-Sound-11K · controlled pairs', { x: MX, y: 1.5, w: 8.6, h: 0.4, fontSize: 16, bold: true, color: C.accent1 });
  text(s, 'Greatest Hits · drumstick on many materials', { x: MX, y: 4.0, w: 8.6, h: 0.4, fontSize: 16, bold: true, color: C.accent3 });
  imgs.forEach(([f, cap], i) => {
    const x = MX + (i % 3) * (iw + gx), y = i < 3 ? 1.95 : 4.45;
    s.addImage({ path: `${IMG}/${f}.png`, x, y, w: iw, h: ih, rounding: false, objectName: name('img'),
      altText: cap, sizing: { type: 'cover', w: iw, h: ih } });
    text(s, cap, { x, y: y + ih + 0.06, w: iw, h: 0.3, fontSize: 12, color: C.text2 });
  });
  const rx = 9.6;
  stat(s, rx, 1.6, 3.2, '16 + 9', 'clips: 8 PhyAV strong/weak pairs + 9 Greatest Hits clips', C.text1);
  stat(s, rx, 3.45, 3.2, '+13.1 dB', 'real level gap between the strong and weak clip of a PhyAV pair (8/8 pairs)', C.accent2);
  stat(s, rx, 5.3, 3.2, '0', 'clips seen in training', C.accent3);
}

// ================= 6. B overview =================
section('B · What PPE sees');
{
  const s = content('B · What does PAVAS actually "see"?',
    '這是我們寫的視覺化工具 ppe_viz.py。它讀 PPE 的三種輸出：SAM2 的 segmentation mask、CUT3R 的 instant_speeds.csv、Qwen 的 mass_estimation.json，' +
    '畫成一支同步的影片。左上是影片加上 mask 和質心軌跡；右上是 PPE 的讀數；中間是速度曲線，陰影代表那一格 PPE 沒有偵測到物體；' +
    '下面是 GT、MMAudio、PAVAS 的頻譜，黃色刻度是 Greatest Hits 的人工敲擊標註。這段是 PPE 正常的例子：鼓棒有被追到，' +
    'VLM 估 0.15 公斤，PAVAS 的敲擊節奏也大致對到 GT。（播放影片）');
  const vw = 8.3;
  video(s, `${AB}/A_gh_2015-09-28-14-21-29-352_0025_PAVAS.mp4`, `${IMG}/b_metal.png`, MX, 1.45, vw,
    'Greatest Hits · metal manhole cover (soundtrack: PAVAS)');
  const rx = MX + vw + 0.35, items = [
    ['1', 'SAM2 mask + 2D centroid trail'],
    ['2', 'PPE readout: object prompt, VLM mass, CUT3R speed'],
    ['3', 'Speed curve at 8 fps — shaded = no mask'],
    ['4', 'GT / MMAudio / PAVAS log-mel, yellow ticks = annotated hits'],
  ];
  items.forEach(([k, t], i) => {
    const y = 1.55 + i * 1.12;
    pill(s, rx, y, k, C.accent3);
    text(s, t, { x: rx + 0.7, y: y - 0.02, w: 12.7 - rx - 0.7, h: 0.95, fontSize: 15 });
  });
  text(s, 'tools/hacker_demo/ppe_viz.py', { x: rx, y: 6.1, w: 12.7 - rx, h: 0.35, fontSize: 12, fontFace: 'Courier New', color: C.text2 });
}

// ================= 7. Finding 1 =================
{
  const s = content('Finding 1: PPE is blind at the moment of impact',
    '第一個發現：書本從 10 公分掉落。注意看速度曲線的陰影區，書在空中的那 1.25 秒，PPE 完全沒有 mask，速度欄位是空的。' +
    '撞擊大約在 2.5 秒，PPE 是書落地之後才重新抓到它。撞擊前它追到的「book」其實是畫面上一個很小的錯誤 mask。' +
    '另外，書落地之後明明是靜止的，速度卻還在每秒 0.03 到 0.15 公尺之間跳，這就是 CUT3R 速度估計的雜訊量級。' +
    '也就是說，在聲音最重要的那一刻，PAVAS 拿不到正確的速度資訊。（播放影片，這支是真實錄音的音軌）');
  const vw = 8.3;
  video(s, `${AB}/A_pa_m01_c03_t08_s02_g013_b_0995_GT.mp4`, `${IMG}/b_book.png`, MX, 1.45, vw,
    'PhyAV · book dropped from 10 cm (soundtrack: real recording)');
  const rx = MX + vw + 0.35, w = 12.7 - rx;
  stat(s, rx, 1.45, w, '1.25 s', 'with no mask while the book is falling — the impact is at 2.5 s', C.accent2);
  stat(s, rx, 3.25, w, '8 fps', 'PPE samples 64 frames per 8 s clip: an impact lasts a few ms', C.text1);
  stat(s, rx, 5.05, w, '±0.1 m/s', 'speed jitter on a book lying still after the drop', C.accent3);
}

// ================= 8. Finding 2 =================
{
  const s = content('Finding 2: PPE often tracks the wrong object',
    '第二個發現：PPE 常常追錯物體。這段是用鼓棒敲石頭，但 PPE 選的移動物體是「person」，其實是拿鼓棒的手臂，Qwen 就估了 72 公斤。' +
    '所以 PAVAS 拿到的物理條件是「一個 72 公斤的人在動」，卻要生成敲石頭的聲音。我們把 Greatest Hits 全部 243 段的 PPE 結果統計了一下：' +
    '有 21% 完全沒追到鼓棒；有 10% 追到的是人或影子，被估成 70 到 80 公斤。（播放影片）');
  const vw = 8.3;
  video(s, `${AB}/A_gh_2015-09-23-16-33-45-338_0230_PAVAS.mp4`, `${IMG}/b_rock.png`, MX, 1.45, vw,
    'Greatest Hits · stick on rock (soundtrack: PAVAS)');
  const rx = MX + vw + 0.35, w = 12.7 - rx;
  stat(s, rx, 1.45, w, '72 kg', 'VLM mass for the tracked "person" (the arm holding the stick)', C.accent2);
  stat(s, rx, 3.25, w, '21%', 'of 243 Greatest Hits clips: the stick is never tracked', C.text1);
  stat(s, rx, 5.05, w, '10%', 'get a person-sized mass (70–80 kg): a person or shadow was tracked', C.accent3);
}

// ================= 9. Listening =================
section('A · Results');
{
  const s = content('Listen: placed gently vs dropped',
    '現在來聽聽看 PAVAS 分不分得出輕重。同一本書，左邊是輕輕放下，右邊是從 10 公分掉落。上排是真實錄音，掉落比輕放大聲 12 dB；' +
    '下排是 PAVAS 生成的，只差 2.7 dB，幾乎聽不出差別。（依序播放四支影片）');
  const vw = 4.2, gx = 0.3, x0 = 3.3, y0 = 1.8, vh = vw * 9 / 16, gy = 0.35;
  text(s, 'Placed gently', { x: x0, y: 1.35, w: vw, h: 0.4, fontSize: 18, bold: true });
  text(s, 'Dropped from 10 cm', { x: x0 + vw + gx, y: 1.35, w: vw, h: 0.4, fontSize: 18, bold: true });
  [['Real', C.text1, 'GT', '+12.0 dB', 'dropped is clearly louder'],
   ['PAVAS', C.accent1, 'PAVAS', '+2.7 dB', 'almost the same']].forEach(([lab, col, tr, big, sub], r) => {
    const y = y0 + r * (vh + gy);
    text(s, lab, { x: MX, y: y + 0.15, w: 2.5, h: 0.5, fontSize: 24, bold: true, color: col });
    text(s, big, { x: MX, y: y + 0.75, w: 2.5, h: 0.8, fontSize: 40, bold: true, color: col, valign: 'bottom' });
    text(s, sub, { x: MX, y: y + 1.6, w: 2.5, h: 0.6, fontSize: 14, color: C.text2 });
    video(s, `${AB}/A_pa_m01_c03_t08_s02_g013_a_6966_${tr}.mp4`, `${IMG}/book_a.png`, x0, y, vw);
    video(s, `${AB}/A_pa_m01_c03_t08_s02_g013_b_0995_${tr}.mp4`, `${IMG}/book_b.png`, x0 + vw + gx, y, vw);
  });
}

// ================= 10. Pairs chart =================
{
  const s = content('Across 8 pairs, PAVAS does no better than chance',
    '把 8 組成對片段都算出來：每組是「強的那段減弱的那段」的峰值音量差。真實錄音 8 組全部是正的，平均 13.1 dB。' +
    'PAVAS 平均只有 0.4 dB，方向對的只有 4 組，跟丟硬幣差不多；MMAudio 是 3 組。也就是說，即使有物理條件，PAVAS 也沒有比不看物理的 MMAudio 好。' +
    '原因就是前面看到的：PPE 在撞擊瞬間常常看不到物體，8 fps 的速度也分不出輕放和用力摔。');
  const labels = ['Trash bin', 'Book', 'Bottle', 'Sink toss', 'Water balloon', 'Paper vs book', 'Tissue pack', 'Box size'];
  const data = [
    { name: 'Real recording', labels, values: [10.6, 12.0, 15.3, 12.2, 29.1, 10.5, 10.0, 5.4] },
    { name: 'MMAudio', labels, values: [0.0, 4.5, 5.4, -3.4, -0.6, -7.4, -4.8, 0.5] },
    { name: 'PAVAS', labels, values: [3.4, 2.7, 5.4, -1.5, -0.7, -5.2, -9.0, 8.3] },
  ];
  s.addChart(pres.charts.BAR, data, {
    x: MX, y: 1.4, w: 8.6, h: 5.4, barDir: 'col', barGrouping: 'clustered', barGapWidthPct: 60,
    chartColors: ['3C4048', '5F6670', '257DE0'],
    showLegend: true, legendPos: 't', legendFontSize: 13, legendColor: '191919', legendFontFace: '+mn-lt',
    catAxisLabelColor: '5F6670', valAxisLabelColor: '5F6670', catAxisLabelFontSize: 12, valAxisLabelFontSize: 12,
    catAxisLabelFontFace: '+mn-lt', valAxisLabelFontFace: '+mn-lt',
    valAxisTitle: 'strong − weak peak level (dB)', showValAxisTitle: true, valAxisTitleColor: '5F6670', valAxisTitleFontSize: 12,
    valGridLine: { color: 'E6E8EC', size: 0.75 }, catGridLine: { style: 'none' },
    catAxisLineShow: true, catAxisLineColor: 'BBBBBB', valAxisLineShow: false,
    showTitle: false, objectName: 'pairs_chart',
  });
  const rx = 9.6, w = 3.1;
  text(s, 'Louder side is the strong one', { x: rx, y: 1.5, w, h: 0.4, fontSize: 15, bold: true, color: C.text2 });
  [['8 / 8', 'Real recording', C.text1], ['4 / 8', 'PAVAS', C.accent1], ['3 / 8', 'MMAudio', C.accent5]].forEach(([b, l, c], i) => {
    stat(s, rx, 1.95 + i * 1.6, w, b, l, c);
  });
}

// ================= 11. Knobs =================
section('C · Physics knobs');
{
  const s = content('C · Turn the knobs: velocity ×0.25 vs ×4',
    '最後是 C，物理旋鈕。PAVAS 的設定檔裡有 object_cond.inference_scale，推論時會把 PPE 的質量和速度直接乘上倍率，' +
    '我們確認過程式碼，在進入正規化之前就乘到 mass_f 和 velocity_f 上，所以旋鈕確實接到了模型。' +
    '左邊是速度乘 0.25，右邊是速度乘 4，照物理來說應該差 24 dB。影片下面五條頻譜分別是 ×0.25、×1、×4、質量 ×4、以及質量和速度都設成 0，' +
    '大家可以看到五條幾乎一模一樣。（播放兩支影片比較）');
  const vw = 5.9, gx = 0.3;
  video(s, `${VC}/C_pa_m01_c03_t08_s02_g013_b_0995_v_x0.25.mp4`, `${IMG}/c_book.png`, MX, 1.45, vw, 'velocity ×0.25 (soundtrack)');
  video(s, `${VC}/C_pa_m01_c03_t08_s02_g013_b_0995_v_x4.mp4`, `${IMG}/c_book.png`, MX + vw + gx, 1.45, vw, 'velocity ×4 (soundtrack)');
  card(s, MX, 5.35, 12.1, 1.4);
  text(s, [
    { text: 'object_cond.inference_scale.velocity=4', options: { fontFace: 'Courier New', color: C.accent3, breakLine: true } },
    { text: '→ networks.py: velocity_f = velocity_f * 4  (before log/z-normalisation; same for mass_f)', options: { fontFace: 'Courier New', color: C.text1 } },
  ], { x: MX + 0.35, y: 5.5, w: 11.4, h: 1.1, fontSize: 14, valign: 'middle' });
}

// ================= 12. Knob result =================
{
  const s = content('The knob effect is 10× smaller than changing the seed',
    '把 25 段影片的結果量化：左邊是生成音訊跟原本相比的 log-mel 差異。我們先確認同樣設定重跑一次差異是 0，所以生成是 deterministic，' +
    '藍色這些差異確實來自旋鈕，但都只有 0.5 到 0.9 dB。相比之下，只換一個 random seed 就有 7.5 dB，換成 MMAudio 也有 4.3 dB。' +
    '右邊是撞擊的峰值音量：把速度乘 4，PAVAS 只大聲 0.04 dB；照物理大約是 12 dB，真實錄音強弱差 13 dB。' +
    '結論是 PAVAS 有吃物理條件，但影響比隨機性小大約 10 倍。');
  const L = ['velocity ×0.25', 'velocity ×4', 'mass ×0.25', 'mass ×4', 'mass = velocity = 0', 'different random seed', 'MMAudio instead'];
  s.addChart(pres.charts.BAR, [{ name: 'mean |Δ log-mel| (dB)', labels: L, values: [0.55, 0.57, 0.64, 0.67, 0.88, 7.47, 4.30] }], {
    x: MX, y: 1.75, w: 6.6, h: 4.6, barDir: 'bar', chartColors: ['257DE0', '257DE0', '257DE0', '257DE0', '257DE0', 'D9531E', 'D9531E'],
    showValue: true, dataLabelPosition: 'outEnd', dataLabelFormatCode: '0.00', dataLabelColor: '191919', dataLabelFontSize: 12,
    dataLabelFontFace: '+mn-lt', catAxisOrientation: 'maxMin', catAxisLabelColor: '191919', catAxisLabelFontSize: 13,
    catAxisLabelFontFace: '+mn-lt', valAxisHidden: true, valGridLine: { style: 'none' }, catGridLine: { style: 'none' },
    catAxisLineShow: false, valAxisMaxVal: 9, barGapWidthPct: 45, showLegend: false, showTitle: false, objectName: 'knob_mel_chart',
  });
  text(s, 'How much does the audio change?', { x: MX, y: 1.35, w: 6.6, h: 0.4, fontSize: 17, bold: true });
  const R = ['PAVAS, velocity ×4', 'PAVAS, strong − weak clip', 'physics: 4× impact speed (≈)', 'real: strong − weak clip'];
  s.addChart(pres.charts.BAR, [{ name: 'peak level change (dB)', labels: R, values: [0.04, 0.43, 12.04, 13.14] }], {
    x: 7.5, y: 1.75, w: 5.25, h: 4.6, barDir: 'bar', chartColors: ['257DE0', '257DE0', 'D9531E', 'D9531E'],
    showValue: true, dataLabelPosition: 'outEnd', dataLabelFormatCode: '+0.00', dataLabelColor: '191919', dataLabelFontSize: 12,
    dataLabelFontFace: '+mn-lt', catAxisOrientation: 'maxMin', catAxisLabelColor: '191919', catAxisLabelFontSize: 13,
    catAxisLabelFontFace: '+mn-lt', valAxisHidden: true, valGridLine: { style: 'none' }, catGridLine: { style: 'none' },
    catAxisLineShow: false, valAxisMaxVal: 16, barGapWidthPct: 45, showLegend: false, showTitle: false, objectName: 'knob_peak_chart',
  });
  text(s, 'How much louder is the impact? (dB)', { x: 7.5, y: 1.35, w: 5.25, h: 0.4, fontSize: 17, bold: true });
  text(s, [
    { text: '■ ', options: { color: C.accent1 } }, { text: 'PAVAS (ours, re-trained)    ' },
    { text: '■ ', options: { color: C.accent2 } }, { text: 'reference    ·    same seed for every knob; an identical rerun changes 0.00 dB' },
  ], { x: MX, y: 6.5, w: 12.1, h: 0.35, fontSize: 12, color: C.text2 });
}

// ================= 13. Takeaways =================
section('Takeaways');
{
  const s = content('Takeaways',
    '總結三點。第一，PAVAS 確實吃了物理條件，旋鈕有接到模型，但對聲音的影響非常小，比換一個 random seed 小 10 倍，在成對片段上也分不出輕重。' +
    '第二，瓶頸有一大部分在 PPE：8 fps 的追蹤在撞擊瞬間常常看不到物體，還會追錯成人或影子，VLM 就給出 70 公斤這種質量。' +
    '第三，要讓物理參數真的能控制聲音，需要更強的訓練訊號，這也是我們 final project 想處理的問題。' +
    '所有程式碼和 demo 影片都放在 tools/hacker_demo，謝謝大家。');
  const tk = [
    ['1', C.accent1, 'Physics is wired in, but barely used', 'Scaling mass or velocity changes the audio 10× less than a new random seed; strong vs weak pairs: 4/8'],
    ['2', C.accent3, 'PPE is the weak link', '8 fps tracking misses the impact, and wrong objects (a person, a shadow) get 70–80 kg'],
    ['3', C.accent2, 'Control needs a stronger training signal', 'For mass and velocity to steer the sound, training has to reward it — our next step'],
  ];
  tk.forEach(([k, col, h, d], i) => {
    const y = 1.5 + i * 1.65;
    card(s, MX, y, 12.1, 1.45);
    pill(s, MX + 0.35, y + 0.47, k, col);
    text(s, h, { x: MX + 1.2, y: y + 0.22, w: 10.6, h: 0.5, fontSize: 21, bold: true });
    text(s, d, { x: MX + 1.2, y: y + 0.75, w: 10.6, h: 0.55, fontSize: 15, color: C.text2 });
  });
  text(s, 'Code + every demo video: tools/hacker_demo/  ·  ppe_viz.py  ·  knob_effect.py  ·  make_sub.py',
    { x: MX, y: 6.5, w: 12.1, h: 0.35, fontSize: 13, fontFace: 'Courier New', color: C.text2 });
}

(async () => {
  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log('wrote', OUT, (fs.statSync(OUT).size / 1e6).toFixed(1), 'MB');
})();
