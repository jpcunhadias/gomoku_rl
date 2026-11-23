// Board panels for the demo: stones, a heat layer (the network's guess or the search's
// visits), the expected line, and a replay of the search in steps. Rebuilt from `data` on
// every call; the only thing sent back to Python is the square a person plays.

const RAMPS = {
  // One hue each, light to dark, same lightness steps. Blue is the network's guess,
  // orange is the search, everywhere on the page.
  net: ["#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7", "#3987e5",
        "#2a78d6", "#256abf", "#1c5cab", "#184f95", "#104281", "#0d366b"],
  // Credit panel ("why"): violet for stones that support the move, grey for stones that
  // work against it. Same lightness steps, so equal credit looks equally strong.
  support: ["#dbddfb", "#cbccf6", "#babbf4", "#aaaaee", "#9a99eb", "#8b88e6", "#7c75e3",
            "#6f67d4", "#625bbd", "#564ea9", "#4a4393", "#3e3780", "#322d6a"],
  against: ["#dfdfdf", "#d0d0d0", "#c1c1c1", "#b2b2b2", "#a3a3a3", "#959595", "#878787",
            "#797979", "#6b6b6b", "#5d5d5d", "#505050", "#444444", "#373737"],
  search: ["#fdd6c8", "#f7c3b0", "#f5ae95", "#ef9a7b", "#ea845e", "#e36f42", "#de5412",
           "#ca4803", "#b43f03", "#9e3703", "#8a2e01", "#752601", "#611e01"],
};
const SURFACE = { light: "#fcfcfb", dark: "#1a1a19" };
const CELL = 48, GAP = 1.5, LEFT = 20, TOP = 2, BOTTOM = 18;
const COLUMNS = "ABCDEFGHJKLMNOPQRST";
const LABEL_FROM = 0.05; // squares with at least this share get their percentage printed
const REPLAY_MS = 1400;
const memory = (window.__gomokuDemoBoards ??= new Map());

const hexToRgb = (h) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16));
const luminance = ([r, g, b]) => {
  const f = (v) => ((v /= 255) <= 0.03928 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4);
  return 0.2126 * f(r) + 0.7152 * f(g) + 0.0722 * f(b);
};

function heatStops(hue, theme) {
  const ramp = RAMPS[hue].map(hexToRgb);
  // Zero is the board itself; more is further from it (darker on light, lighter on dark).
  return theme === "dark"
    ? [hexToRgb(SURFACE.dark), ...ramp.slice(1).reverse()]
    : [hexToRgb(SURFACE.light), ...ramp.slice(0, 12)];
}

function heatColor(stops, share) {
  const t = Math.max(0, Math.min(1, share)) * (stops.length - 1);
  const i = Math.min(stops.length - 2, Math.floor(t));
  const f = t - i;
  return stops[i].map((v, k) => Math.round(v + (stops[i + 1][k] - v) * f));
}

const percent = (share) =>
  share <= 0 ? "0%" : share < 0.005 ? "under 1%" : `${Math.round(share * 100)}%`;
const signed = (v) => (v < -0.005 ? "−" : v > 0.005 ? "+" : "") + Math.abs(v).toFixed(2);
const squareName = (r, c, size) => `${COLUMNS[c]}${size - r}`;
const sideName = (p) => (p === 1 ? "Black" : "White");

function detectTheme(el) {
  const probe = document.createElement("span");
  probe.style.cssText = "display:none;color:var(--st-background-color, #ffffff)";
  el.appendChild(probe);
  const m = getComputedStyle(probe).color.match(/[\d.]+/g) || [255, 255, 255];
  probe.remove();
  return luminance(m.slice(0, 3).map(Number)) < 0.2 ? "dark" : "light";
}

export default function (component) {
  const { data, parentElement, setTriggerValue } = component;
  if (!data) return;
  const size = data.size;
  const root = parentElement.querySelector(".gd-root");
  const theme = detectTheme(root);
  root.dataset.theme = theme;
  root.classList.toggle("gd-compact", !!data.compact);

  const frameCount = Math.max(...data.models.map((m) => m.frames.length));
  const saved = memory.get(data.key) || {};
  const fresh = saved.id !== data.id;
  const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  const state = {
    frame: fresh ? (data.animate && !reducedMotion && frameCount > 1 ? 0 : frameCount - 1)
                 : Math.min(saved.frame ?? frameCount - 1, frameCount - 1),
    cursor: null, // [panel, row, col] under the pointer or the keyboard
    timer: null,
  };
  const remember = () => memory.set(data.key, { id: data.id, frame: state.frame });

  const stoneAt = new Map(data.stones.map(([r, c, p]) => [r * size + c, p]));
  // Facts from the rules (demo/boards.py fact_marks): a word on the square, a tooltip line.
  const marks = new Map((data.marks || []).map((m) => [m.square[0] * size + m.square[1], m]));

  const frameOf = (panel) => {
    const frames = data.models[panel.model].frames;
    return frames[Math.min(state.frame, frames.length - 1)];
  };

  function shares(panel) {
    const model = data.models[panel.model];
    if (panel.show === "prior") return { values: model.prior, pick: model.first_guess };
    const frame = frameOf(panel);
    const total = frame.visits.reduce((a, b) => a + b, 0);
    return {
      values: frame.visits.map((v) => (total ? v / total : 0)),
      pick: frame.line.length ? frame.line[0] : null,
    };
  }

  // Credit on each stone, scaled by the largest absolute value on the board.
  function creditFill(panel, k) {
    const v = panel.credit[k] || 0;
    if (!v || !stoneAt.has(k)) return heatColor(heatStops("support", theme), 0);
    const scale = Math.max(...panel.credit.map(Math.abs)) || 1;
    return heatColor(heatStops(v > 0 ? "support" : "against", theme), Math.abs(v) / scale);
  }

  function supportShare(panel, k) {
    const positive = panel.credit.reduce((a, v, i) => a + (stoneAt.has(i) && v > 0 ? v : 0), 0);
    const v = panel.credit[k] || 0;
    return positive > 0 && v > 0 ? v / positive : 0;
  }

  function boardSvg(panel, index) {
    if (panel.show === "credit") return creditSvg(panel, index);
    const stops = heatStops(panel.hue, theme);
    const { values, pick } = shares(panel);
    const line = panel.show === "search" && panel.line !== false ? frameOf(panel).line : [];
    const ghost = new Map(line.map(([r, c], i) => [r * size + c, i]));
    const width = LEFT + size * CELL + 2, height = TOP + size * CELL + BOTTOM;
    const out = [];
    out.push(`<rect class="gd-board" x="${LEFT - 1}" y="${TOP - 1}" width="${size * CELL + 2}" height="${size * CELL + 2}" rx="5"/>`);
    for (let r = 0; r < size; r++) {
      out.push(`<text class="gd-axis" x="${LEFT - 7}" y="${TOP + r * CELL + CELL / 2 + 4}" text-anchor="middle">${size - r}</text>`);
      out.push(`<text class="gd-axis" x="${LEFT + r * CELL + CELL / 2}" y="${height - 4}" text-anchor="middle">${COLUMNS[r]}</text>`);
    }
    for (let r = 0; r < size; r++) {
      for (let c = 0; c < size; c++) {
        const k = r * size + c;
        const x = LEFT + c * CELL, y = TOP + r * CELL, cx = x + CELL / 2, cy = y + CELL / 2;
        const share = values[k] || 0;
        const rgb = heatColor(stops, share);
        // 0.18 is where black and white text have the same contrast against the fill.
        const ink = luminance(rgb) > 0.18 ? "#0b0b0b" : "#ffffff";
        const picked = pick && pick[0] === r && pick[1] === c;
        const inset = picked ? 4.5 : GAP / 2;
        out.push(`<rect x="${x + inset}" y="${y + inset}" width="${CELL - 2 * inset}" height="${CELL - 2 * inset}" rx="3" fill="rgb(${rgb})"/>`);
        if (picked) {
          out.push(`<rect class="gd-pick" x="${x + 1.5}" y="${y + 1.5}" width="${CELL - 3}" height="${CELL - 3}" rx="4.5"/>`);
        }
        const stone = stoneAt.get(k);
        if (stone) {
          out.push(`<circle class="gd-stone gd-s${stone}" cx="${cx}" cy="${cy}" r="17.5"/>`);
          if (data.last && data.last[0] === r && data.last[1] === c) {
            out.push(`<circle class="gd-last gd-s${stone}" cx="${cx}" cy="${cy}" r="3.5"/>`);
          }
        } else {
          const step = ghost.get(k);
          const mark = marks.get(k);
          // A square on the expected line already carries a stone and a number; the mark
          // stays on the other board, in the tooltip and in the sentence under the boards.
          if (mark && step === undefined) {
            out.push(`<rect class="gd-mark" x="${x + 6}" y="${y + 6}" width="${CELL - 12}" height="${CELL - 12}" rx="2" stroke="${ink}"/>`);
            out.push(`<text class="gd-markword" x="${cx}" y="${y + 16}" text-anchor="middle" fill="${ink}">${mark.word}</text>`);
          }
          if (step !== undefined) {
            const side = step % 2 === 0 ? data.to_move : 3 - data.to_move;
            out.push(`<circle class="gd-ghost gd-s${side}" cx="${cx}" cy="${cy - 4}" r="12"/>`);
            out.push(`<text class="gd-ghostnum gd-s${side}" x="${cx}" y="${cy + 0.5}" text-anchor="middle">${step + 1}</text>`);
          }
          if (share >= LABEL_FROM || (picked && share > 0)) {
            const low = step !== undefined;
            const drop = mark && !low ? 7 : 0;
            out.push(`<text class="gd-share${low ? " gd-low" : ""}" x="${cx}" y="${low ? y + CELL - 5.5 : cy + 4.5 + drop}" text-anchor="middle" fill="${ink}">${Math.round(share * 100)}%</text>`);
          }
        }
        out.push(`<rect class="gd-hit" data-p="${index}" data-r="${r}" data-c="${c}" x="${x}" y="${y}" width="${CELL}" height="${CELL}"/>`);
      }
    }
    if (state.cursor && state.cursor[0] === index) {
      const [, r, c] = state.cursor;
      out.push(`<rect class="gd-cursor" x="${LEFT + c * CELL + 1}" y="${TOP + r * CELL + 1}" width="${CELL - 2}" height="${CELL - 2}" rx="4"/>`);
    }
    return `<svg viewBox="0 0 ${width} ${height}" role="img" aria-label="${panel.alt || panel.title}">${out.join("")}</svg>`;
  }

  function creditSvg(panel, index) {
    const key = new Set((panel.key || []).map(([r, c]) => r * size + c));
    const width = LEFT + size * CELL + 2, height = TOP + size * CELL + BOTTOM;
    const out = [];
    out.push(`<rect class="gd-board" x="${LEFT - 1}" y="${TOP - 1}" width="${size * CELL + 2}" height="${size * CELL + 2}" rx="5"/>`);
    for (let r = 0; r < size; r++) {
      out.push(`<text class="gd-axis" x="${LEFT - 7}" y="${TOP + r * CELL + CELL / 2 + 4}" text-anchor="middle">${size - r}</text>`);
      out.push(`<text class="gd-axis" x="${LEFT + r * CELL + CELL / 2}" y="${height - 4}" text-anchor="middle">${COLUMNS[r]}</text>`);
    }
    for (let r = 0; r < size; r++) {
      for (let c = 0; c < size; c++) {
        const k = r * size + c;
        const x = LEFT + c * CELL, y = TOP + r * CELL, cx = x + CELL / 2, cy = y + CELL / 2;
        const rgb = creditFill(panel, k);
        const ink = luminance(rgb) > 0.18 ? "#0b0b0b" : "#ffffff";
        out.push(`<rect x="${x + GAP / 2}" y="${y + GAP / 2}" width="${CELL - GAP}" height="${CELL - GAP}" rx="3" fill="rgb(${rgb})"/>`);
        const stone = stoneAt.get(k);
        if (stone) {
          if (key.has(k)) {
            out.push(`<circle class="gd-keyring" cx="${cx}" cy="${cy}" r="21.5" stroke="${ink}"/>`);
          }
          out.push(`<circle class="gd-stone gd-s${stone}" cx="${cx}" cy="${cy}" r="15"/>`);
          const share = supportShare(panel, k);
          if (share >= 0.1) {
            out.push(`<text class="gd-stonelabel gd-s${stone}" x="${cx}" y="${cy + 4}" text-anchor="middle">${Math.round(share * 100)}%</text>`);
          }
        } else {
          const mark = marks.get(k);
          if (mark) {
            out.push(`<rect class="gd-mark" x="${x + 6}" y="${y + 6}" width="${CELL - 12}" height="${CELL - 12}" rx="2" stroke="${ink}"/>`);
            out.push(`<text class="gd-markword" x="${cx}" y="${y + 16}" text-anchor="middle" fill="${ink}">${mark.word}</text>`);
          }
        }
        out.push(`<rect class="gd-hit" data-p="${index}" data-r="${r}" data-c="${c}" x="${x}" y="${y}" width="${CELL}" height="${CELL}"/>`);
      }
    }
    if (state.cursor && state.cursor[0] === index) {
      const [, r, c] = state.cursor;
      out.push(`<rect class="gd-cursor" x="${LEFT + c * CELL + 1}" y="${TOP + r * CELL + 1}" width="${CELL - 2}" height="${CELL - 2}" rx="4"/>`);
    }
    return `<svg viewBox="0 0 ${width} ${height}" role="img" aria-label="${panel.alt || panel.title}">${out.join("")}</svg>`;
  }

  function creditTip(panel, r, c) {
    const k = r * size + c;
    const lines = [`<b>${squareName(r, c, size)}</b>`];
    const stone = stoneAt.get(k);
    if (!stone) {
      const mark = marks.get(k);
      if (mark) lines.push(mark.tip);
      else lines.push("Empty: only stones get credit");
      return lines;
    }
    const v = panel.credit[k] || 0;
    lines.push(`${sideName(stone)} stone`);
    if (v > 0) lines.push(`Supports the move: ${Math.round(supportShare(panel, k) * 100)}% of all support`);
    else if (v < 0) lines.push("Works against the move");
    else lines.push("No credit either way");
    lines.push(`Credit ${signed(v)} (change in log-probability)`);
    if ((panel.key || []).some(([kr, kc]) => kr === r && kc === c)) {
      lines.push("Part of the threat, by the rules");
    }
    return lines;
  }

  function subtitle(panel) {
    if (panel.show === "credit") return panel.subtitle || "";
    if (panel.show === "prior" || !panel.progress) return panel.subtitle || "";
    const frame = frameOf(panel);
    const budget = data.models[panel.model].budget;
    return `${frame.sims} of ${budget} simulations`;
  }

  function tipLines(index, r, c) {
    const panel = data.panels[index];
    if (panel.show === "credit") return creditTip(panel, r, c);
    const model = data.models[panel.model];
    const k = r * size + c;
    const lines = [`<b>${squareName(r, c, size)}</b>`];
    const stone = stoneAt.get(k);
    if (stone) return [`<b>${squareName(r, c, size)}</b>`, `${sideName(stone)} stone`];
    if (panel.plain) return lines;
    const mark = marks.get(k);
    if (mark) lines.push(mark.tip);
    const frame = frameOf(panel);
    const total = frame.visits.reduce((a, b) => a + b, 0);
    lines.push(`First guess: ${percent(model.prior[k])}`);
    if (total) {
      lines.push(`Search: ${percent(frame.visits[k] / total)} (${frame.visits[k]} of ${total} simulations)`);
      const v = frame.value[k];
      lines.push(v === null ? "Value after this move: not searched" : `Value after this move: ${signed(v)} for ${sideName(data.to_move)}`);
    } else {
      lines.push("Search: not started");
    }
    if (panel.show === "search") {
      const at = frame.line.findIndex(([lr, lc]) => lr === r && lc === c);
      if (at >= 0) lines.push(`Move ${at + 1} of the expected line`);
    }
    return lines;
  }

  const panelsEl = root.querySelector(".gd-panels");
  const tip = root.querySelector(".gd-tip");
  const live = root.querySelector(".gd-live");
  const progress = root.querySelector(".gd-progress");

  function render() {
    panelsEl.innerHTML = data.panels
      .map((panel, i) => {
        if (panel.show === "credit") {
          const against = heatStops("against", theme).slice().reverse();
          const support = heatStops("support", theme);
          const both = [...against, ...support.slice(1)].map((s) => `rgb(${s})`).join(",");
          return `<section class="gd-panel">
          <header><h3>${panel.title}</h3><p>${subtitle(panel)}</p></header>
          <div class="gd-svg" tabindex="0" data-p="${i}" aria-label="${panel.title}. Arrow keys move over the squares.">${boardSvg(panel, i)}</div>
          <footer><span class="gd-scale"><span>against</span><i class="gd-wide" style="background:linear-gradient(90deg,${both})"></i><span>supports</span></span><span class="gd-key"><i class="gd-keyringdot"></i> part of the threat</span></footer>
        </section>`;
        }
        const scaleStops = heatStops(panel.hue, theme);
        const gradient = scaleStops.map((s) => `rgb(${s})`).join(",");
        const line = panel.show === "search" && panel.line !== false
          ? `<span class="gd-key"><i class="gd-keydot">1</i> expected line</span>` : "";
        return `<section class="gd-panel">
          <header><h3>${panel.title}</h3><p>${subtitle(panel)}</p></header>
          <div class="gd-svg" tabindex="0" data-p="${i}" aria-label="${panel.title}. Arrow keys move over the squares${data.interactive ? ", Enter plays the square" : ""}.">${boardSvg(panel, i)}</div>
          <footer${panel.plain ? " hidden" : ""}><span class="gd-scale"><span>0%</span><i style="background:linear-gradient(90deg,${gradient})"></i><span>100% ${panel.scale || ""}</span></span>${line}</footer>
        </section>`;
      })
      .join("");
    if (progress) {
      const range = progress.querySelector("input");
      range.max = frameCount - 1;
      range.value = state.frame;
      const sims = data.models[0].frames[Math.min(state.frame, data.models[0].frames.length - 1)].sims;
      range.setAttribute("aria-valuetext", `${sims} simulations`);
      progress.hidden = frameCount < 2 || !!data.compact;
    }
  }

  // The replay only redraws the boards, so focus and hover survive it.
  function redrawBoards() {
    panelsEl.querySelectorAll(".gd-panel").forEach((el, i) => {
      el.querySelector(".gd-svg").innerHTML = boardSvg(data.panels[i], i);
      el.querySelector("header p").textContent = subtitle(data.panels[i]);
    });
    if (progress) progress.querySelector("input").value = state.frame;
    if (state.cursor) showTip();
  }

  function stop() {
    if (state.timer) clearInterval(state.timer);
    state.timer = null;
    if (progress) progress.querySelector("button").textContent = "Replay the search";
  }

  function play() {
    stop();
    state.frame = 0;
    redrawBoards();
    progress.querySelector("button").textContent = "Stop";
    state.timer = setInterval(() => {
      state.frame += 1;
      if (state.frame >= frameCount - 1) {
        state.frame = frameCount - 1;
        stop();
      }
      remember();
      redrawBoards();
    }, REPLAY_MS / frameCount);
  }

  function showTip() {
    const [index, r, c] = state.cursor;
    const lines = tipLines(index, r, c);
    tip.innerHTML = lines.join("<br>");
    tip.hidden = false;
    const host = root.getBoundingClientRect();
    const hit = panelsEl.querySelector(`.gd-hit[data-p="${index}"][data-r="${r}"][data-c="${c}"]`);
    if (!hit) return;
    const box = hit.getBoundingClientRect();
    const left = Math.min(Math.max(4, box.left - host.left + box.width / 2 - tip.offsetWidth / 2), host.width - tip.offsetWidth - 4);
    const above = box.top - host.top - tip.offsetHeight - 6;
    tip.style.left = `${left}px`;
    tip.style.top = `${above < 0 ? box.bottom - host.top + 6 : above}px`;
  }

  function setCursor(next, announce) {
    state.cursor = next;
    panelsEl.querySelectorAll(".gd-panel").forEach((el, i) => {
      el.querySelector(".gd-svg").innerHTML = boardSvg(data.panels[i], i);
    });
    if (next) {
      showTip();
      if (announce) live.textContent = tip.innerText.replace(/\n/g, ". ");
    } else {
      tip.hidden = true;
    }
  }

  function playSquare(r, c) {
    if (!data.interactive || stoneAt.has(r * size + c)) return;
    stop();
    setTriggerValue("played", { row: r, col: c });
  }

  const onMove = (e) => {
    const hit = e.target.closest?.(".gd-hit");
    if (!hit) return;
    const next = [Number(hit.dataset.p), Number(hit.dataset.r), Number(hit.dataset.c)];
    if (!state.cursor || next.some((v, i) => v !== state.cursor[i])) setCursor(next, false);
  };
  const onLeave = () => setCursor(null, false);
  const onClick = (e) => {
    const hit = e.target.closest?.(".gd-hit");
    if (hit) playSquare(Number(hit.dataset.r), Number(hit.dataset.c));
  };
  const onKey = (e) => {
    const holder = e.target.closest?.(".gd-svg");
    if (!holder) return;
    const index = Number(holder.dataset.p);
    const start = shares(data.panels[index]).pick || [Math.floor(size / 2), Math.floor(size / 2)];
    let [, r, c] = state.cursor && state.cursor[0] === index ? state.cursor : [index, ...start];
    const step = { ArrowUp: [-1, 0], ArrowDown: [1, 0], ArrowLeft: [0, -1], ArrowRight: [0, 1] }[e.key];
    if (step) {
      if (state.cursor && state.cursor[0] === index) {
        r = Math.max(0, Math.min(size - 1, r + step[0]));
        c = Math.max(0, Math.min(size - 1, c + step[1]));
      }
      e.preventDefault();
      setCursor([index, r, c], true);
      panelsEl.querySelector(`.gd-svg[data-p="${index}"]`).focus();
    } else if ((e.key === "Enter" || e.key === " ") && state.cursor) {
      e.preventDefault();
      playSquare(state.cursor[1], state.cursor[2]);
    } else if (e.key === "Escape") {
      setCursor(null, false);
    }
  };
  const onRange = (e) => {
    stop();
    state.frame = Number(e.target.value);
    remember();
    redrawBoards();
  };
  const onReplay = () => (state.timer ? (stop(), (state.frame = frameCount - 1), remember(), redrawBoards()) : play());

  root.classList.toggle("gd-interactive", !!data.interactive);
  tip.hidden = true; // the markup outlives a position; a tooltip from the last one must not
  render();
  remember();
  panelsEl.addEventListener("pointermove", onMove);
  panelsEl.addEventListener("pointerleave", onLeave);
  panelsEl.addEventListener("click", onClick);
  panelsEl.addEventListener("keydown", onKey);
  if (progress) {
    progress.querySelector("input").addEventListener("input", onRange);
    progress.querySelector("button").addEventListener("click", onReplay);
    if (state.frame < frameCount - 1) play();
  }

  return () => {
    stop();
    panelsEl.removeEventListener("pointermove", onMove);
    panelsEl.removeEventListener("pointerleave", onLeave);
    panelsEl.removeEventListener("click", onClick);
    panelsEl.removeEventListener("keydown", onKey);
    if (progress) {
      progress.querySelector("input").removeEventListener("input", onRange);
      progress.querySelector("button").removeEventListener("click", onReplay);
    }
  };
}
