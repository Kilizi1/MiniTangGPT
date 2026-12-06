/* MiniTangGPT — Pure JS From-Scratch Transformer Inference Engine (INT8 Per-Row + KV-Cache)
 * Architecture: Pre-RMSNorm + RoPE (half-split) + GQA + SwiGLU + Tied LM Head
 * Zero dependencies; runs identically in Browser (file://) and Node.js.
 */
(function (root, factory) {
  if (typeof module === "object" && module.exports) {
    module.exports = factory();
  } else {
    root.MiniTangEngine = factory();
  }
})(typeof self !== "undefined" ? self : this, function () {
  "use strict";

  function decodeBase64ToBytes(b64) {
    if (typeof Buffer !== "undefined" && typeof Buffer.from === "function") {
      const buf = Buffer.from(b64, "base64");
      return new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength);
    }
    const binStr = atob(b64);
    const bytes = new Uint8Array(binStr.length);
    for (let i = 0; i < binStr.length; i++) {
      bytes[i] = binStr.charCodeAt(i);
    }
    return bytes;
  }

  function decodeUtf8(bytes) {
    if (typeof TextDecoder !== "undefined") {
      return new TextDecoder("utf-8").decode(bytes);
    }
    return Buffer.from(bytes.buffer, bytes.byteOffset, bytes.byteLength).toString("utf8");
  }

  function matvecInt8(q, scales, rows, cols, x, out) {
    for (let r = 0; r < rows; r++) {
      const base = r * cols;
      let sum = 0.0;
      let c = 0;
      const limit = cols - 3;
      for (; c < limit; c += 4) {
        sum +=
          q[base + c] * x[c] +
          q[base + c + 1] * x[c + 1] +
          q[base + c + 2] * x[c + 2] +
          q[base + c + 3] * x[c + 3];
      }
      for (; c < cols; c++) {
        sum += q[base + c] * x[c];
      }
      out[r] = sum * scales[r];
    }
  }

  function rmsNorm(x, weight, eps, out) {
    const n = x.length;
    let ss = 0.0;
    for (let i = 0; i < n; i++) ss += x[i] * x[i];
    const inv = 1.0 / Math.sqrt(ss / n + eps);
    for (let i = 0; i < n; i++) out[i] = x[i] * inv * weight[i];
  }

  function makeRng(seed) {
    let s = (seed >>> 0) || 0x9e3779b9;
    return function () {
      s ^= s << 13;
      s ^= s >>> 17;
      s ^= s << 5;
      return ((s >>> 0) / 4294967296.0);
    };
  }

  const VALID_REDUPLICATIVES = new Set([
    "萧","悠","漠","微","茫","寂","青","淡","重","点","处","年","夜","朝","日",
    "纷","依","迢","深","清","凄","历","飘","冥","亭","盈","悄","缓","冉","皎",
    "渺","耿","苍","萋","漫","浩","落","郁","飒","淅","猎","瑟","匆","迟","徐",
    "密","疏","隐","遥","滔","滚","阵","声","片","行","步","寸","字","句","双",
    "对","山","水","花","柳","风","雨","云","烟","霜","雪","月","星","灯","影",
    "遥","亭","娟","姗","皎","盈","凄","楚","惨","皎","袅","绵","迢","叠","层"
  ]);

  function checkMeterStrict(formTok, text) {
    const expClauses = (formTok === "<五绝>" || formTok === "<七绝>") ? 4 : 8;
    const expLen = (formTok === "<五绝>" || formTok === "<五律>") ? 5 : 7;
    const clauses = text.split(/[，。？！\n]/).map((s) => s.trim()).filter(Boolean);
    if (clauses.length !== expClauses) return false;
    return clauses.every((c) => c.length === expLen && /^[\u4e00-\u9fff]+$/.test(c));
  }

  function scorePoemDraft(formTok, text, trace) {
    const isJueju = formTok === "<五绝>" || formTok === "<七绝>";
    const meterOk = checkMeterStrict(formTok, text);
    const clauses = text.split(/[，。？！\n]/).map((s) => s.trim()).filter(Boolean);
    const hanzi = Array.from(text).filter((ch) => /[\u4e00-\u9fff]/.test(ch));

    // 1. Meter score (0 or 40)
    const meterScore = meterOk ? 40.0 : 0.0;

    // 2. Stutter / invalid adjacent duplicate detection within each clause
    let badStutters = 0;
    const freq = Object.create(null);
    const bigrams = Object.create(null);
    let dupBigrams = 0;
    for (const cl of clauses) {
      const chars = Array.from(cl);
      for (let i = 0; i < chars.length; i++) {
        const ch = chars[i];
        if (!/[\u4e00-\u9fff]/.test(ch)) continue;
        freq[ch] = (freq[ch] || 0) + 1;
        if (i > 0 && chars[i] === chars[i - 1]) {
          // Valid reduplicatives usually appear at positions (0,1) or (2,3) or (4,5) and in whitelist;
          // triple repeat (AAA) or non-whitelist adjacent repeat is always penalized
          const isTriple = i >= 2 && chars[i - 2] === ch;
          if (isTriple || !VALID_REDUPLICATIVES.has(ch)) {
            badStutters++;
          }
        }
        if (i > 0) {
          const bg = chars[i - 1] + ch;
          if (chars[i - 1] !== ch) {
            bigrams[bg] = (bigrams[bg] || 0) + 1;
            if (bigrams[bg] > 1) dupBigrams++;
          }
        }
      }
    }

    // 3. Global character overuse penalty
    const maxAllowed = isJueju ? 2 : 3;
    let overuse = 0;
    for (const k in freq) {
      if (freq[k] > maxAllowed) overuse += freq[k] - maxAllowed;
    }

    const stutterPenalty = badStutters * 28.0;
    const repeatPenalty = overuse * 10.0 + dupBigrams * 16.0;

    // 4. Lexical diversity (0..25)
    const uniqueCount = Object.keys(freq).length;
    const diversityRatio = hanzi.length > 0 ? uniqueCount / hanzi.length : 0.0;
    const diversityScore = diversityRatio * 25.0;

    // 5. Fluency (model's mean log-prob on unforced tokens, mapped to 0..20)
    let lpSum = 0.0;
    let lpCnt = 0;
    for (const t of trace) {
      if (!t.forced && typeof t.logProb === "number") {
        lpSum += t.logProb;
        lpCnt++;
      }
    }
    const avgLogProb = lpCnt > 0 ? lpSum / lpCnt : -4.0;
    // Typical good Tang token avgLogProb is around -1.2 to -3.0
    const fluencyScore = Math.max(0.0, Math.min(20.0, (avgLogProb + 4.5) * 6.0));

    const total = Math.round((meterScore + diversityScore + fluencyScore - stutterPenalty - repeatPenalty) * 10) / 10;
    const tags = [];
    if (meterOk) tags.push("格律合规");
    else tags.push("格律破例");
    if (badStutters > 0) tags.push(`叠字口吃×${badStutters}`);
    if (overuse > 0 || dupBigrams > 0) tags.push(`重字偏多`);
    if (badStutters === 0 && overuse === 0 && dupBigrams === 0) tags.push("无异常复读");

    return {
      total,
      meterOk,
      badStutters,
      overuse,
      dupBigrams,
      diversityPct: Math.round(diversityRatio * 100),
      avgLogProb: Math.round(avgLogProb * 100) / 100,
      tags,
    };
  }

  class MiniTangModel {
    constructor(uint8Bytes) {
      const dv = new DataView(uint8Bytes.buffer, uint8Bytes.byteOffset, uint8Bytes.byteLength);
      const magic = String.fromCharCode(uint8Bytes[0], uint8Bytes[1], uint8Bytes[2], uint8Bytes[3]);
      if (magic !== "TGPT") {
        throw new Error("Invalid TGPT binary magic: " + magic);
      }
      const headerLen = dv.getUint32(4, true);
      const headerBytes = uint8Bytes.subarray(8, 8 + headerLen);
      const header = JSON.parse(decodeUtf8(headerBytes));
      const padH = (4 - ((8 + headerLen) % 4)) % 4;
      const payloadOffset = uint8Bytes.byteOffset + 8 + headerLen + padH;
      const buf = uint8Bytes.buffer;

      this.cfg = header.cfg;
      this.itos = header.itos;
      this.refCheck = header.ref_check || null;
      this.stoi = Object.create(null);
      for (let i = 0; i < this.itos.length; i++) {
        this.stoi[this.itos[i]] = i;
      }

      // Map all tensors directly onto ArrayBuffer views (zero-copy!)
      this.tensors = Object.create(null);
      for (const spec of header.tensors) {
        if (spec.mode === "int8") {
          const [rows, cols] = spec.shape;
          const scales = new Float32Array(buf, payloadOffset + spec.s_off, rows);
          const q = new Int8Array(buf, payloadOffset + spec.q_off, rows * cols);
          this.tensors[spec.name] = { mode: "int8", rows, cols, scales, q };
        } else {
          const len = spec.shape[0];
          const data = new Float32Array(buf, payloadOffset + spec.off, len);
          this.tensors[spec.name] = { mode: "f32", len, data };
        }
      }

      // Precompute RoPE cos/sin table
      const headDim = this.cfg.d_model / this.cfg.n_heads;
      const half = headDim / 2;
      const maxT = this.cfg.max_seq_len;
      const theta = this.cfg.rope_theta || 10000.0;
      this.headDim = headDim;
      this.halfDim = half;
      this.kvDim = this.cfg.n_kv_heads * headDim;
      this.nRep = this.cfg.n_heads / this.cfg.n_kv_heads;
      this.ropeCos = new Float32Array(maxT * half);
      this.ropeSin = new Float32Array(maxT * half);
      for (let pos = 0; pos < maxT; pos++) {
        for (let i = 0; i < half; i++) {
          const freq = 1.0 / Math.pow(theta, (2 * i) / headDim);
          const ang = pos * freq;
          this.ropeCos[pos * half + i] = Math.cos(ang);
          this.ropeSin[pos * half + i] = Math.sin(ang);
        }
      }

      // Scratch buffers for single-token inference
      const d = this.cfg.d_model;
      const ff = this.cfg.d_ff;
      this.x = new Float32Array(d);
      this.xb = new Float32Array(d);
      this.q = new Float32Array(d);
      this.k = new Float32Array(this.kvDim);
      this.v = new Float32Array(this.kvDim);
      this.attnOut = new Float32Array(d);
      this.projOut = new Float32Array(d);
      this.gate = new Float32Array(ff);
      this.up = new Float32Array(ff);
      this.scores = new Float32Array(maxT);
      this.logits = new Float32Array(this.cfg.vocab_size);

      // Per-layer KV caches
      this.kCache = [];
      this.vCache = [];
      for (let l = 0; l < this.cfg.n_layers; l++) {
        this.kCache.push(new Float32Array(maxT * this.kvDim));
        this.vCache.push(new Float32Array(maxT * this.kvDim));
      }
      this.pos = 0;
    }

    static fromBase64(b64) {
      return new MiniTangModel(decodeBase64ToBytes(b64));
    }

    resetCache() {
      this.pos = 0;
    }

    snapshotPrefix() {
      const p = this.pos;
      const len = p * this.kvDim;
      const ks = [];
      const vs = [];
      for (let l = 0; l < this.cfg.n_layers; l++) {
        ks.push(this.kCache[l].slice(0, len));
        vs.push(this.vCache[l].slice(0, len));
      }
      return { pos: p, ks, vs, lastLogits: this.logits.slice() };
    }

    restorePrefix(snap) {
      this.pos = snap.pos;
      for (let l = 0; l < this.cfg.n_layers; l++) {
        this.kCache[l].set(snap.ks[l], 0);
        this.vCache[l].set(snap.vs[l], 0);
      }
      this.logits.set(snap.lastLogits);
      return this.logits;
    }

    computeTokenLogProb(logits, tokenId) {
      const V = logits.length;
      let maxL = -1e30;
      for (let i = 0; i < V; i++) {
        if (logits[i] > maxL) maxL = logits[i];
      }
      let sumE = 0.0;
      for (let i = 0; i < V; i++) {
        sumE += Math.exp(logits[i] - maxL);
      }
      return (logits[tokenId] - maxL) - Math.log(sumE || 1.0);
    }

    encodePrompt(formTok, title, prefixBody) {
      const ids = [
        this.stoi["<BOS>"],
        this.stoi[formTok] ?? this.stoi["<七绝>"],
        this.stoi["<题>"],
      ];
      const cleanTitle = (title || "无题").trim().slice(0, 10);
      for (const ch of cleanTitle) {
        ids.push(this.stoi[ch] !== undefined ? this.stoi[ch] : this.stoi["<UNK>"]);
      }
      ids.push(this.stoi["<诗>"]);
      if (prefixBody) {
        for (const ch of prefixBody) {
          ids.push(this.stoi[ch] !== undefined ? this.stoi[ch] : this.stoi["<UNK>"]);
        }
      }
      return ids;
    }

    _applyRopeInPlace(vec, nHeads, pos) {
      const hd = this.headDim;
      const half = this.halfDim;
      const rOff = pos * half;
      for (let h = 0; h < nHeads; h++) {
        const base = h * hd;
        for (let i = 0; i < half; i++) {
          const x1 = vec[base + i];
          const x2 = vec[base + half + i];
          const c = this.ropeCos[rOff + i];
          const s = this.ropeSin[rOff + i];
          vec[base + i] = x1 * c - x2 * s;
          vec[base + half + i] = x2 * c + x1 * s;
        }
      }
    }

    forwardStep(tokenId, computeLogits) {
      const cfg = this.cfg;
      const d = cfg.d_model;
      const eps = cfg.norm_eps || 1e-5;
      const pos = this.pos;
      if (pos >= cfg.max_seq_len) {
        throw new Error("Sequence length exceeded max_seq_len=" + cfg.max_seq_len);
      }

      // 1. Dequantize token embedding row
      const emb = this.tensors["tok_emb"];
      const eBase = tokenId * d;
      const eScale = emb.scales[tokenId];
      for (let i = 0; i < d; i++) {
        this.x[i] = emb.q[eBase + i] * eScale;
      }

      const scaleAttn = 1.0 / Math.sqrt(this.headDim);

      // 2. Transformer blocks
      for (let l = 0; l < cfg.n_layers; l++) {
        const prefix = "l" + l + ".";
        rmsNorm(this.x, this.tensors[prefix + "attn_norm"].data, eps, this.xb);

        const wq = this.tensors[prefix + "wq"];
        const wk = this.tensors[prefix + "wk"];
        const wv = this.tensors[prefix + "wv"];
        const wo = this.tensors[prefix + "wo"];

        matvecInt8(wq.q, wq.scales, wq.rows, wq.cols, this.xb, this.q);
        matvecInt8(wk.q, wk.scales, wk.rows, wk.cols, this.xb, this.k);
        matvecInt8(wv.q, wv.scales, wv.rows, wv.cols, this.xb, this.v);

        this._applyRopeInPlace(this.q, cfg.n_heads, pos);
        this._applyRopeInPlace(this.k, cfg.n_kv_heads, pos);

        // Store K, V in cache
        const kc = this.kCache[l];
        const vc = this.vCache[l];
        const kvOff = pos * this.kvDim;
        kc.set(this.k, kvOff);
        vc.set(this.v, kvOff);

        // Grouped-Query Causal Self-Attention
        for (let h = 0; h < cfg.n_heads; h++) {
          const kvH = Math.floor(h / this.nRep);
          const qOff = h * this.headDim;
          const kvHeadOff = kvH * this.headDim;

          let maxScore = -1e30;
          for (let t = 0; t <= pos; t++) {
            const kBase = t * this.kvDim + kvHeadOff;
            let dot = 0.0;
            for (let i = 0; i < this.headDim; i++) {
              dot += this.q[qOff + i] * kc[kBase + i];
            }
            const sc = dot * scaleAttn;
            this.scores[t] = sc;
            if (sc > maxScore) maxScore = sc;
          }

          let expSum = 0.0;
          for (let t = 0; t <= pos; t++) {
            const e = Math.exp(this.scores[t] - maxScore);
            this.scores[t] = e;
            expSum += e;
          }
          const invSum = 1.0 / expSum;

          for (let i = 0; i < this.headDim; i++) {
            let acc = 0.0;
            for (let t = 0; t <= pos; t++) {
              acc += (this.scores[t] * invSum) * vc[t * this.kvDim + kvHeadOff + i];
            }
            this.attnOut[qOff + i] = acc;
          }
        }

        matvecInt8(wo.q, wo.scales, wo.rows, wo.cols, this.attnOut, this.projOut);
        for (let i = 0; i < d; i++) this.x[i] += this.projOut[i];

        // SwiGLU FFN
        rmsNorm(this.x, this.tensors[prefix + "ffn_norm"].data, eps, this.xb);
        const wg = this.tensors[prefix + "w_gate"];
        const wu = this.tensors[prefix + "w_up"];
        const wd = this.tensors[prefix + "w_down"];
        matvecInt8(wg.q, wg.scales, wg.rows, wg.cols, this.xb, this.gate);
        matvecInt8(wu.q, wu.scales, wu.rows, wu.cols, this.xb, this.up);
        for (let i = 0; i < cfg.d_ff; i++) {
          const g = this.gate[i];
          const silu = g / (1.0 + Math.exp(-g));
          this.gate[i] = silu * this.up[i];
        }
        matvecInt8(wd.q, wd.scales, wd.rows, wd.cols, this.gate, this.projOut);
        for (let i = 0; i < d; i++) this.x[i] += this.projOut[i];
      }

      this.pos = pos + 1;
      if (!computeLogits) return null;

      rmsNorm(this.x, this.tensors["final_norm"].data, eps, this.xb);
      matvecInt8(emb.q, emb.scales, emb.rows, emb.cols, this.xb, this.logits);
      return this.logits;
    }

    getTopKProbs(logits, k, temperature) {
      const V = logits.length;
      const temp = temperature > 0.01 ? temperature : 1.0;
      let maxL = -1e30;
      for (let i = 0; i < V; i++) {
        const v = logits[i] / temp;
        if (v > maxL) maxL = v;
      }
      let sumE = 0.0;
      const top = [];
      for (let i = 0; i < V; i++) {
        if (i === 0 || i === 1 || (i >= 3 && i <= 9)) continue;
        const e = Math.exp(logits[i] / temp - maxL);
        sumE += e;
        if (top.length < k || e > top[top.length - 1].e) {
          top.push({ id: i, char: this.itos[i], logit: logits[i], e });
          top.sort((a, b) => b.e - a.e);
          if (top.length > k) top.pop();
        }
      }
      return top.map((it) => ({
        id: it.id,
        char: it.char,
        logit: it.logit,
        prob: it.e / (sumE || 1.0),
      }));
    }

    sampleNext(logits, temperature, topK, rng) {
      const V = logits.length;
      if (temperature <= 0.0) {
        let bestId = 2;
        let bestV = -1e30;
        for (let i = 0; i < V; i++) {
          if (i === 0 || i === 1 || (i >= 3 && i <= 9)) continue;
          if (logits[i] > bestV) {
            bestV = logits[i];
            bestId = i;
          }
        }
        return bestId;
      }
      const cands = this.getTopKProbs(logits, Math.max(1, topK || 30), temperature);
      let total = 0.0;
      for (const c of cands) total += c.prob;
      let r = rng() * total;
      for (const c of cands) {
        r -= c.prob;
        if (r <= 0) return c.id;
      }
      return cands[0].id;
    }

    generateSync(opts) {
      const formTok = opts.form || "<七绝>";
      const title = opts.title || "秋夜";
      const acrostic = (opts.acrostic || "").replace(/[^\u4e00-\u9fff]/g, "");
      const prefixBody = opts.prefixBody || "";
      const temperature = opts.temperature !== undefined ? opts.temperature : 0.72;
      const topK = opts.topK !== undefined ? opts.topK : 30;
      const maxNew = opts.maxNewTokens || 76;
      const seed = opts.seed !== undefined ? opts.seed : Date.now();
      const rng = makeRng(seed);

      const promptIds = this.encodePrompt(formTok, title, prefixBody);
      this.resetCache();

      let logits = null;
      for (let i = 0; i < promptIds.length; i++) {
        logits = this.forwardStep(promptIds[i], i === promptIds.length - 1);
      }

      const eosId = this.stoi["<EOS>"];
      const trace = [];
      let text = prefixBody;
      let clauseIdx = 0;
      let atClauseStart = prefixBody.length === 0;

      for (let step = 0; step < maxNew; step++) {
        if (this.pos >= this.cfg.max_seq_len) break;
        const top5 = this.getTopKProbs(logits, 5, temperature > 0 ? temperature : 1.0);
        let nextId;
        let forced = false;
        if (atClauseStart && clauseIdx < acrostic.length) {
          const ch = acrostic[clauseIdx];
          if (this.stoi[ch] !== undefined) {
            nextId = this.stoi[ch];
            forced = true;
          } else {
            nextId = this.sampleNext(logits, temperature, topK, rng);
          }
          clauseIdx++;
        } else {
          nextId = this.sampleNext(logits, temperature, topK, rng);
        }

        if (nextId === eosId) break;
        const ch = this.itos[nextId];
        const logProb = this.computeTokenLogProb(logits, nextId);
        text += ch;
        trace.push({ char: ch, id: nextId, forced, logProb, top5 });
        atClauseStart = ch === "，" || ch === "\n";
        logits = this.forwardStep(nextId, true);
      }
      const score = scorePoemDraft(formTok, text, trace);
      return { text, trace, score };
    }

    generateBestOfN(opts) {
      const n = Math.max(1, Math.min(12, opts.n || 6));
      const formTok = opts.form || "<七绝>";
      const title = opts.title || "秋夜";
      const acrostic = (opts.acrostic || "").replace(/[^\u4e00-\u9fff]/g, "");
      const prefixBody = opts.prefixBody || "";
      const temperature = opts.temperature !== undefined ? opts.temperature : 0.75;
      const topK = opts.topK !== undefined ? opts.topK : 30;
      const maxNew = opts.maxNewTokens || ((formTok === "<五绝>" || formTok === "<七绝>") ? 40 : 76);
      const baseSeed = opts.seed !== undefined ? opts.seed : (Date.now() >>> 0);

      const t0 = typeof performance !== "undefined" ? performance.now() : Date.now();
      const promptIds = this.encodePrompt(formTok, title, prefixBody);
      this.resetCache();
      for (let i = 0; i < promptIds.length; i++) {
        this.forwardStep(promptIds[i], i === promptIds.length - 1);
      }
      const snap = this.snapshotPrefix();
      const eosId = this.stoi["<EOS>"];

      const candidates = [];
      let totalTokens = 0;

      for (let d = 0; d < n; d++) {
        let logits = this.restorePrefix(snap);
        const rng = makeRng((baseSeed + d * 2654435761) >>> 0);
        const trace = [];
        let text = prefixBody;
        let clauseIdx = 0;
        let atClauseStart = prefixBody.length === 0;

        for (let step = 0; step < maxNew; step++) {
          if (this.pos >= this.cfg.max_seq_len) break;
          const top5 = this.getTopKProbs(logits, 5, temperature > 0 ? temperature : 1.0);
          let nextId;
          let forced = false;
          if (atClauseStart && clauseIdx < acrostic.length) {
            const ch = acrostic[clauseIdx];
            if (this.stoi[ch] !== undefined) {
              nextId = this.stoi[ch];
              forced = true;
            } else {
              nextId = this.sampleNext(logits, temperature, topK, rng);
            }
            clauseIdx++;
          } else {
            nextId = this.sampleNext(logits, temperature, topK, rng);
          }
          if (nextId === eosId) break;
          const ch = this.itos[nextId];
          const logProb = this.computeTokenLogProb(logits, nextId);
          text += ch;
          trace.push({ char: ch, id: nextId, forced, logProb, top5 });
          atClauseStart = ch === "，" || ch === "\n";
          logits = this.forwardStep(nextId, true);
        }
        totalTokens += trace.length;
        const score = scorePoemDraft(formTok, text, trace);
        candidates.push({ draftIndex: d + 1, text, trace, score });
      }

      candidates.sort((a, b) => b.score.total - a.score.total);
      const t1 = typeof performance !== "undefined" ? performance.now() : Date.now();
      const elapsedSec = Math.max(0.001, (t1 - t0) / 1000);
      return {
        best: candidates[0],
        candidates,
        elapsedSec,
        totalTokens,
        tps: totalTokens / elapsedSec,
      };
    }
  }

  return { MiniTangModel, decodeBase64ToBytes, scorePoemDraft, checkMeterStrict };
});
