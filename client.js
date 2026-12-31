// dsh-two-ears — Client 半 (v0.2)：设置 → DSH ASR 语音识别。多引擎（TinyASR 多语言包 / hKomi 日语模型），下载/删除/启用，hKomi backend 选择。
window.__ModuleLoader__.load({
  id: "dsh-two-ears",
  factory(require) {
    const React = require("react");
    const h = React.createElement;
    const API_URL = "/dshasr/api";

    const CSS = [
      ".tas-root{display:flex;flex-direction:column;gap:14px;padding:4px 2px 28px;font-size:13px;color:var(--dsw-alias-label-primary,inherit)}",
      ".tas-title{margin:0;font-size:16px;font-weight:600;color:var(--dsw-alias-label-primary,inherit)}",
      ".tas-desc{margin:0;font-size:12px;line-height:1.65;color:var(--dsw-alias-label-secondary,rgba(128,128,128,.9))}",
      ".tas-card{border:1px solid var(--dsw-alias-border-l1,rgba(128,128,128,.28));border-radius:12px;padding:12px 14px;background:var(--dsw-alias-bg-base,transparent);display:flex;flex-direction:column;gap:6px}",
      ".tas-card b{font-weight:600}",
      ".tas-meta{font-size:11px;line-height:1.6;color:var(--dsw-alias-label-secondary,rgba(128,128,128,.9));word-break:break-all}",
      ".tas-toolbar{display:flex;gap:8px;align-items:center;flex-wrap:wrap}",
      ".tas-input{flex:1;min-width:160px;padding:7px 10px;border-radius:8px;border:1px solid var(--dsw-alias-border-l1,rgba(128,128,128,.35));background:var(--dsw-alias-bg-base,transparent);color:var(--dsw-alias-label-primary,inherit);font-size:12px;font-family:inherit}",
      ".tas-input:focus{outline:none;border-color:var(--dsw-alias-brand-primary,#4f46e5)}",
      ".tas-list{display:flex;flex-direction:column;border:1px solid var(--dsw-alias-border-l1,rgba(128,128,128,.22));border-radius:12px;padding:2px 12px}",
      ".tas-row{display:flex;align-items:center;gap:10px;padding:9px 0;border-bottom:1px solid var(--dsw-alias-border-l1,rgba(128,128,128,.16))}",
      ".tas-row:last-child{border-bottom:none}",
      ".tas-check{width:15px;height:15px;accent-color:var(--dsw-alias-brand-primary,#4f46e5);cursor:pointer;flex:none}",
      ".tas-check:disabled{cursor:default;opacity:.5}",
      ".tas-main{flex:1;min-width:0;display:flex;flex-direction:column;gap:2px}",
      ".tas-name{font-size:13px;font-weight:500;color:var(--dsw-alias-label-primary,inherit)}",
      ".tas-code{margin-left:6px;font-size:11px;font-weight:400;color:var(--dsw-alias-label-secondary,rgba(128,128,128,.9));font-family:ui-monospace,Menlo,Consolas,monospace}",
      ".tas-sub{font-size:11px;line-height:1.5;color:var(--dsw-alias-label-secondary,rgba(128,128,128,.9))}",
      ".tas-err{color:var(--dsw-alias-state-error-primary,#d1242f)}",
      ".tas-side{display:flex;align-items:center;gap:8px;flex:none}",
      ".tas-badge{font-size:11px;padding:1px 7px;border-radius:999px;border:1px solid var(--dsw-alias-border-l1,rgba(128,128,128,.3));color:var(--dsw-alias-label-secondary,rgba(128,128,128,.9));white-space:nowrap}",
      ".tas-badge.on{color:var(--dsw-alias-state-success-primary,#2ea043);border-color:var(--dsw-alias-state-success-primary,#2ea043)}",
      ".tas-btn{padding:5px 11px;border-radius:8px;border:1px solid var(--dsw-alias-border-l1,rgba(128,128,128,.35));background:transparent;color:var(--dsw-alias-label-primary,inherit);font-size:12px;font-family:inherit;cursor:pointer;white-space:nowrap}",
      ".tas-btn:disabled{opacity:.45;cursor:default}",
      ".tas-btn.danger{color:var(--dsw-alias-state-error-primary,#d1242f)}",
      ".tas-btn.on{border-color:var(--dsw-alias-brand-primary,#4f46e5);color:var(--dsw-alias-brand-primary,#4f46e5);font-weight:600}",
      ".tas-engines{display:flex;gap:10px;flex-wrap:wrap}",
      ".tas-engine{flex:1;min-width:220px;text-align:left;cursor:pointer;border:1px solid var(--dsw-alias-border-l1,rgba(128,128,128,.28));border-radius:12px;padding:10px 12px;background:transparent;color:var(--dsw-alias-label-primary,inherit);font-family:inherit}",
      ".tas-engine.on{border-color:var(--dsw-alias-brand-primary,#4f46e5);box-shadow:0 0 0 1px var(--dsw-alias-brand-primary,#4f46e5)}",
      ".tas-engine .t{font-size:13px;font-weight:600;margin-bottom:3px;display:block}",
      ".tas-engine .d{font-size:11px;line-height:1.5;color:var(--dsw-alias-label-secondary,rgba(128,128,128,.9))}",
      ".tas-prog{display:flex;align-items:center;gap:6px;flex:1;min-width:90px;max-width:170px}",
      ".tas-bar{flex:1;height:4px;border-radius:2px;background:rgba(128,128,128,.25);overflow:hidden}",
      ".tas-bar>i{display:block;height:100%;background:var(--dsw-alias-brand-primary,#4f46e5)}",
      ".tas-pct{font-size:11px;color:var(--dsw-alias-label-secondary,rgba(128,128,128,.9));font-variant-numeric:tabular-nums;white-space:nowrap}",
    ].join("\n");

    function call(payload) {
      return fetch(API_URL, {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify(payload),
      }).then(function (r) {
        return r.text().then(function (t) {
          var j = null;
          try { j = JSON.parse(t); } catch (e) { j = null; }
          if (!r.ok) throw new Error((j && j.error) || ("服务返回 HTTP " + r.status));
          if (!j) throw new Error("接口返回了非 JSON 响应");
          return j;
        });
      });
    }

    function RowProgress(props) {
      var p = props.m;
      var pct = p.progress || 0;
      var unzip = p.phase === "unzip";
      return h("div", { className: "tas-prog" },
        h("div", { className: "tas-bar" }, h("i", { style: { width: (unzip ? 100 : pct) + "%" } })),
        h("span", { className: "tas-pct" }, unzip ? "解压中…" : (pct + "%")));
    }

    function TinyAsrPage() {
      var stPair = React.useState(null); var st = stPair[0], setSt = stPair[1];
      var errPair = React.useState(""); var err = errPair[0], setErr = errPair[1];
      var busyPair = React.useState(""); var busy = busyPair[0], setBusy = busyPair[1];
      var qPair = React.useState(""); var q = qPair[0], setQ = qPair[1];
      var seqRef = React.useRef(0);

      React.useEffect(function () {
        var my = seqRef.current;
        call({ action: "state" }).then(function (j) {
          if (my !== seqRef.current) return;
          if (j && j.ok) { setSt(j); setErr(""); } else { setErr((j && j.error) || "读取状态失败"); }
        }).catch(function (e) { if (my === seqRef.current) setErr("无法连接插件的管理接口：" + String((e && e.message) || e)); });
      }, []);

      var anyDownloading = !!(st && st.engines && st.engines.some(function (e) {
        var list = e.packs || e.models || [];
        return list.some(function (p) { return p.downloading; });
      }));
      React.useEffect(function () {
        if (!anyDownloading) return undefined;
        var t = setInterval(function () {
          var my = seqRef.current;
          call({ action: "state" }).then(function (j) { if (my === seqRef.current && j && j.ok) setSt(j); }).catch(function () { if (my === seqRef.current) setErr("状态同步中断，点击「刷新」重试"); });
        }, 700);
        return function () { clearInterval(t); };
      }, [anyDownloading]);

      function act(payload, tag) {
        seqRef.current += 1;
        var my = seqRef.current;
        setBusy(tag || payload.action);
        call(payload).then(function (j) {
          if (my !== seqRef.current) return;
          if (j && j.ok) { setSt(j); setErr(""); }
          else { setErr((j && j.error) || "操作失败"); if (j && j.engines) setSt(j); }
        }).catch(function (e) { if (my === seqRef.current) setErr("请求失败：" + String((e && e.message) || e)); }).then(function () { if (my === seqRef.current) setBusy(""); });
      }

      var engines = st && Array.isArray(st.engines) ? st.engines : [];
      var cur = null;
      for (var ei = 0; ei < engines.length; ei++) if (engines[ei].id === (st && st.engine)) cur = engines[ei];

      var header = h("div", null,
        h("h2", { className: "tas-title" }, "DSH ASR · 语音识别（TinyASR / hKomi）"),
        h("p", { className: "tas-desc" }, "本地离线的语音转文字引擎。在设置里选一个当前引擎并下载/启用模型，之后在会话里输入 /dshasr 启用，再把本地音频或视频文件路径发给模型即可转写。"));

      var usage = h("div", { className: "tas-card" },
        h("div", { className: "tas-desc" }, h("b", null, "怎么用")),
        h("div", { className: "tas-desc" }, "1. 在下面选择引擎（TinyASR 多语言 / hKomi 日语），下载模型并勾选启用；TinyASR 可搜索并下载 38 个语言包，hKomi 提供 5 个日语量化模型可选。"),
        h("div", { className: "tas-desc" }, "2. 在会话输入框输入 /dshasr 选择这条指令（可带消息，如 /dshasr 帮我转写 D:\\clip.mp4），发送消息。"),
        h("div", { className: "tas-desc" }, "3. dshasr_transcribe 常驻在每个会话的工具列表里（工具定义固定 → 长会话里开关不会让提示缓存失效）；发 /dshasr 只给当前会话放行调用（未启用时调用会被拒绝），/dshasr off 关闭；状态随会话保存，重启后保持。"),
        h("div", { className: "tas-desc" }, "4. 模型调用工具时，插件自动用 ffmpeg 抽取音频/视频音轨并转成 16 kHz 单声道再交给对应引擎；短音频（≤300 秒）直接返回文本与词级时间戳。"),
        h("div", { className: "tas-desc" }, "5. 长音频自动流水线：分析音频能量，只在静音处切块（每块不超过模型可承受时长），逐块转写后按切点偏移回正时间轴并合并成 SRT/TXT（写到输入同目录，或模型指定的 output 路径）；会话里的模型只收到摘要和文件路径。"));

      var engineSwitch = null;
      if (st) {
        engineSwitch = h("div", { className: "tas-engines" }, engines.map(function (e) {
          var on = e.id === st.engine;
          return h("button", { key: e.id, className: "tas-engine" + (on ? " on" : ""), disabled: busy !== "", onClick: function () { if (!on) act({ action: "setEngine", engine: e.id }, "setEngine"); } },
            h("span", { className: "t" }, (on ? "● " : "○ ") + e.title),
            h("span", { className: "d" }, e.desc));
        }));
      }

      var metaLine = st ? h("div", { className: "tas-meta" },
        "ffmpeg " + (st.ffmpegAvailable ? "就绪" : "缺失（请安装 ffmpeg 或设置 TINYASR_FFMPEG）"),
        st.dataDir ? h("div", null, "数据目录：" + st.dataDir) : null) : null;

      var errBox = err ? h("div", { className: "tas-card" }, h("div", { className: "tas-desc tas-err" }, err)) : null;

      var panel = null;
      if (!st) {
        panel = (err ? null : h("div", { className: "tas-desc" }, "正在读取状态…"));
      } else if (cur && cur.id === "tinyasr") {
        var packs = cur.packs || [];
        var ql = q.trim().toLowerCase();
        var visible = ql === "" ? packs : packs.filter(function (p) {
          return (p.id + " " + p.zh + " " + p.en + " " + (p.langs || []).join(" ")).toLowerCase().indexOf(ql) >= 0;
        });
        var inst = 0, en = 0;
        for (var i = 0; i < packs.length; i++) { if (packs[i].installed) inst++; if (packs[i].enabled) en++; }
        var rows = visible.map(function (p) {
          var isBusy = busy !== "";
          var statusText = p.downloading ? "下载中" : (p.installed ? (p.enabled ? "已启用" : "已下载") : "未下载");
          var side;
          if (p.downloading) side = h(RowProgress, { m: p });
          else if (p.installed) side = h("button", { className: "tas-btn danger", disabled: isBusy, onClick: function () { act({ action: "delete", engine: "tinyasr", pack: p.id }, "delete:" + p.id); } }, "删除");
          else side = h("button", { className: "tas-btn", disabled: isBusy, onClick: function () { act({ action: "download", engine: "tinyasr", pack: p.id }, "download:" + p.id); } }, busy === "download:" + p.id ? "准备下载…" : "下载");
          return h("div", { className: "tas-row", key: p.id },
            h("input", { type: "checkbox", className: "tas-check", checked: !!p.enabled, disabled: !p.installed || isBusy, "aria-label": "启用 " + p.id, onChange: function (ev) { act({ action: "enable", engine: "tinyasr", pack: p.id, enabled: ev.target.checked }, "enable:" + p.id); } }),
            h("div", { className: "tas-main" },
              h("div", { className: "tas-name" }, p.zh, h("span", { className: "tas-code" }, p.id)),
              h("div", { className: "tas-sub" }, "语言代码: " + (p.langs || []).join(" / ") + " · 约 " + p.sizeMiB + " MB"),
              p.error ? h("div", { className: "tas-sub tas-err" }, "下载失败：" + p.error) : null),
            h("div", { className: "tas-side" },
              h("span", { className: "tas-badge" + (p.enabled ? " on" : "") }, statusText),
              p.downloading ? h("button", { className: "tas-btn danger", disabled: isBusy, onClick: function () { act({ action: "cancel", engine: "tinyasr", pack: p.id }, "cancel:" + p.id); } }, "取消") : side));
        });
        panel = h("div", { style: { display: "flex", flexDirection: "column", gap: "10px" } },
          h("div", { className: "tas-meta" }, "已下载 " + inst + " / " + packs.length + " 个语言包 · 已启用 " + en + " 个 · 引擎 " + (cur.cliAvailable ? "就绪" : "缺失") + " · VAD " + (cur.vadInstalled ? "已就绪" : "首次使用时自动下载")),
          h("div", { className: "tas-toolbar" },
            h("input", { className: "tas-input", placeholder: "搜索语言 / 代码，例如 日语、zh、en…", value: q, onChange: function (ev) { setQ(ev.target.value); } }),
            h("button", { className: "tas-btn", disabled: busy !== "", onClick: function () { act({ action: "state" }, "refresh"); } }, "刷新")),
          h("div", { className: "tas-list" }, rows.length > 0 ? rows : h("div", { className: "tas-row" }, h("div", { className: "tas-desc" }, ql !== "" ? "没有匹配的语言包" : "语言包目录为空"))),
          h("div", { className: "tas-meta" }, "TinyASR 语言包来自 TelegramMessenger/TinyASR（hf-mirror 镜像，失败回退 huggingface.co），下载后解压为 .tzf 存到 models 目录；删除会同时取消勾选。共用 Silero VAD（约 1.8 MB）在首次下载或转写时自动获取。"));
      } else if (cur && cur.id === "hkomi") {
        var models = cur.models || [];
        var rt = cur.runtime || {};
        var backend = cur.backend || "auto";
        var bList = [["auto", "自动（优先 GPU）"], ["vulkan", "Vulkan GPU"], ["cpu", "CPU"]];
        var bBtns = bList.map(function (b) {
          return h("button", { key: b[0], className: "tas-btn" + (backend === b[0] ? " on" : ""), disabled: busy !== "", onClick: function () { if (backend !== b[0]) act({ action: "setBackend", backend: b[0] }, "setBackend"); } }, b[1]);
        });
        var mrows = models.map(function (m) {
          var isBusy = busy !== "";
          var statusText = m.downloading ? "下载中" : (m.installed ? (m.active ? "已启用" : "已下载") : "未下载");
          var side;
          if (m.downloading) side = h(RowProgress, { m: m });
          else if (m.installed) side = h("button", { className: "tas-btn danger", disabled: isBusy, onClick: function () { act({ action: "delete", engine: "hkomi", pack: m.id }, "hdelete:" + m.id); } }, "删除");
          else side = h("button", { className: "tas-btn", disabled: isBusy, onClick: function () { act({ action: "download", engine: "hkomi", pack: m.id }, "hdownload:" + m.id); } }, busy === "hdownload:" + m.id ? "准备下载…" : "下载");
          return h("div", { className: "tas-row", key: m.id },
            h("input", { type: "checkbox", className: "tas-check", checked: !!m.active, disabled: !m.installed || isBusy, "aria-label": "启用 " + m.id, onChange: function (ev) { act({ action: "enable", engine: "hkomi", pack: m.id, enabled: ev.target.checked }, "henable:" + m.id); } }),
            h("div", { className: "tas-main" },
              h("div", { className: "tas-name" }, m.name, h("span", { className: "tas-code" }, m.id)),
              h("div", { className: "tas-sub" }, m.desc + " · 约 " + m.sizeMB + " MB"),
              m.error ? h("div", { className: "tas-sub tas-err" }, "下载失败：" + m.error) : null),
            h("div", { className: "tas-side" },
              h("span", { className: "tas-badge" + (m.active ? " on" : "") }, statusText),
              m.downloading ? h("button", { className: "tas-btn danger", disabled: isBusy, onClick: function () { act({ action: "cancel", engine: "hkomi", pack: m.id }, "hcancel:" + m.id); } }, "取消") : side));
        });
        var activeModel = null;
        for (var mi = 0; mi < models.length; mi++) if (models[mi].active) activeModel = models[mi];
        panel = h("div", { style: { display: "flex", flexDirection: "column", gap: "10px" } },
          h("div", { className: "tas-meta" }, "hKomi 运行时：Python " + (rt.pythonAvailable ? "就绪" : "缺失") + " · transcribe.dll " + (rt.dllAvailable ? "就绪" : "缺失") + " · 推理后端 " + backend + " · 当前模型 " + (activeModel ? activeModel.name : "未启用")),
          h("div", { className: "tas-toolbar" },
            h("span", { className: "tas-desc" }, "推理后端："),
            bBtns,
            h("button", { className: "tas-btn", disabled: busy !== "", onClick: function () { act({ action: "state" }, "refresh"); } }, "刷新")),
          h("div", { className: "tas-list" }, mrows),
          (function () {
            var am = cur.asmr || {};
            var aBusy = busy === "asmr:download" || busy === "asmr:cancel" || busy === "asmr:delete" || busy === "asmr:enable";
            var aState = am.downloading ? "下载中 " + (am.progress || 0) + "%" : (am.installed ? (am.enabled ? "已开启" : "已下载") : "未下载");
            var aSide;
            if (am.downloading) aSide = h("button", { className: "tas-btn danger", disabled: busy !== "", onClick: function () { act({ action: "cancel", engine: "asmr", pack: "asmr-repair" }, "asmr:cancel"); } }, "取消");
            else if (am.installed) aSide = h("button", { className: "tas-btn danger", disabled: busy !== "", onClick: function () { act({ action: "delete", engine: "asmr", pack: "asmr-repair" }, "asmr:delete"); } }, "删除");
            else aSide = h("button", { className: "tas-btn", disabled: busy !== "", onClick: function () { act({ action: "download", engine: "asmr", pack: "asmr-repair" }, "asmr:download"); } }, busy === "asmr:download" ? "准备下载…" : "下载");
            return h("div", { className: "tas-row", key: "asmr-repair" },
              h("input", { type: "checkbox", className: "tas-check", checked: !!am.enabled, disabled: !am.installed || busy !== "", "aria-label": "启用 ASMR 防复读补写", onChange: function (ev) { act({ action: "enable", engine: "asmr", pack: "asmr-repair", enabled: ev.target.checked }, "asmr:enable"); } }),
              h("div", { className: "tas-main" },
                h("div", { className: "tas-name" }, am.name || "ASMR 防复读补写（ONNX W8）", h("span", { className: "tas-code" }, "asmr-repair")),
                h("div", { className: "tas-sub" }, (am.desc || "") + " · 约 " + (am.sizeMB || 623) + " MB · onnxruntime " + (am.runtimeAvailable ? "已随插件提供" : "缺失")),
                h("div", { className: "tas-sub" }, "作为 hKomi 的可选补写：开关打开 = hKomi 词级时间轴 + ASMR（no_repeat_ngram_size=5）补写复读/截断缺口；开关关闭 = 仅用 hKomi 缺口按静音切小段重转。"),
                am.error ? h("div", { className: "tas-sub tas-err" }, "下载失败：" + am.error) : null),
              h("div", { className: "tas-side" },
                h("span", { className: "tas-badge" + (am.enabled ? " on" : "") }, aState),
                h("span", { className: "tas-desc" }, "补写开关"),
                aSide));
          })(),
          h("div", { className: "tas-meta" }, "hKomi 模型来自 hKomi/hkomi-transcribe-{nano,pico}-ja-GGUF（hf-mirror 镜像，失败回退 huggingface.co），直接保存到 hkomi 目录。日语专用；实测 BC-160 上 Nano Q8_0 Vulkan 约 87× 实时、CPU 约 12× 实时。勾选即设为当前 hKomi 模型（单选）。Vulkan 后端需显卡驱动支持 Vulkan；auto 会自动选最佳设备，CPU 最慢但兼容。"));
      } else if (st) {
        panel = h("div", { className: "tas-desc" }, "未找到当前引擎的信息。");
      }

      return h("div", { className: "tas-root" }, h("style", null, CSS), header, usage, engineSwitch, metaLine, errBox, panel);
    }

    return {
      inject: ["slots"],
      apply: function (ctx) {
        ctx.slots.inject("settings.section", function () {
          return ctx.slots.register({
            name: "settings.section",
            id: "dshasr",
            order: 210,
            label: "DSH ASR 语音识别",
          }, TinyAsrPage);
        });
      },
    };
  },
});
