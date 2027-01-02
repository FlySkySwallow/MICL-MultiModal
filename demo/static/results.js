(() => {
    "use strict";

    const {byId, request, exportPage} = window.ActICLDemo;
    const datasets = byId("result-datasets");
    const modes = byId("result-modes");
    const refresh = byId("refresh-results");
    const exportButton = byId("export-screenshot");
    const modelNames = {sft: "仅 SFT", joint_rl: "联合 RL"};
    const baselineNames = {none: "零样本", random: "随机 4 条", retrieve: "相似度 4 条"};
    const ablationNames = {
        joint_control: "完整联合 RL",
        without_acquisition: "去掉选例训练",
        without_answering: "去掉回答训练",
        rl_only: "去掉 SFT",
    };
    const modeNames = {adaptive: "自适应", fixed_4: "固定 4 条"};
    const number = new Intl.NumberFormat("zh-CN", {maximumFractionDigits: 0});
    let results = null;

    function element(tag, text) {
        const node = document.createElement(tag);
        if (text !== undefined) node.textContent = text;
        return node;
    }

    function scoreValue(score, metric) {
        if (score == null) return "—";
        return metric === "CIDEr" ? score.toFixed(4) : `${(score * 100).toFixed(2)}%`;
    }

    function scoreDelta(delta, metric) {
        if (delta == null) return {value: "—", unit: "", trend: "neutral"};
        const cider = metric === "CIDEr";
        const magnitude = (Math.abs(delta) * (cider ? 1 : 100)).toFixed(cider ? 4 : 2);
        const sign = Number(magnitude) === 0 ? "" : (delta < 0 ? "−" : "+");
        return {value: sign + magnitude, unit: cider ? "CIDEr" : "百分点",
                trend: sign === "+" ? "up" : (sign === "−" ? "down" : "neutral")};
    }

    function staticBaselines(dataset) {
        return Object.keys(baselineNames).map((mode) => ({
            label: baselineNames[mode], kind: "baseline",
            score: results.baselines.find((row) => row.mode === mode && row.dataset === dataset)?.mean_score,
        }));
    }

    function drawScores(rows, info, sampleCount) {
        const maxScore = Math.max(0, ...rows.map((row) => row.score ?? 0));
        // All bars start at zero. CIDEr uses a shorter, labeled axis for these caption scores.
        const max = info.metric === "CIDEr" ? Math.min(1, Math.max(0.05, Math.ceil(maxScore * 20) / 20)) : 1;
        byId("score-metric").textContent = info.metric;
        byId("score-caption").textContent = `${info.label} · ${info.task}` +
            (sampleCount == null ? "" : ` · ${number.format(sampleCount)} 道留出题`);
        byId("score-chart").replaceChildren(...rows.map(({label, kind, score}) => {
            const item = element("li");
            const name = element("span", label);
            name.className = "series-name";
            const track = element("span");
            track.className = "series-track";
            track.dataset.kind = kind;
            track.setAttribute("aria-hidden", "true");
            const fill = element("span");
            fill.style.width = `${Math.max(0, Math.min(1, (score ?? 0) / max)) * 100}%`;
            track.append(fill);
            const value = element("span", scoreValue(score, info.metric));
            value.className = "series-score";
            item.append(name, track, value);
            return item;
        }));
        const ticks = element("div");
        ticks.className = "axis-ticks";
        for (let position = 0; position <= 4; position++) {
            ticks.append(element("span", info.metric === "CIDEr" ? (position * max / 4).toFixed(3) : `${position * 25}%`));
        }
        byId("score-axis").replaceChildren(ticks);
    }

    function drawSummary(sft, rl, info, mode) {
        const delta = scoreDelta(sft && rl ? rl.mean_score - sft.mean_score : null, info.metric);
        byId("delta-value").textContent = delta.value;
        byId("delta-value").parentNode.dataset.trend = delta.trend;
        byId("delta-unit").textContent = delta.unit;
        byId("delta-detail").textContent = sft && rl
            ? `${modeNames[mode]} · ${scoreValue(sft.mean_score, info.metric)} → ${scoreValue(rl.mean_score, info.metric)}`
            : "等待 SFT 和联合 RL 的配对结果";
        const measures = [
            ["保留示例的题目占比", row => row.requests ? `${(100 * row.nonempty_commits / row.requests).toFixed(1)}%` : "—"],
            ["平均保留示例", row => row.mean_retained_examples.toFixed(2)],
            ["平均获取 token", row => number.format(row.mean_acquisition_tokens)],
            ["预算失败", row => number.format(row.budget_failures)],
            ["工具调用被拒 / 总调用", row => `${number.format(row.rejected_calls)} / ${number.format(row.calls)}`],
        ];
        byId("resource-body").replaceChildren(...measures.map(([label, show]) => {
            const tr = element("tr");
            const th = element("th", label);
            th.scope = "row";
            tr.append(th, element("td", sft ? show(sft) : "—"), element("td", rl ? show(rl) : "—"));
            return tr;
        }));
    }

    function statusText(run) {
        if (run.status === "complete") return "已评测";
        if (run.status === "evaluating") return `评测分片 ${run.completed_shards}/3`;
        if (run.status === "awaiting_evaluation") return "训练完成 · 待评测";
        if (run.status === "training") return `已保存 ${run.saved_steps} / 889 步`;
        return "待训练";
    }

    function drawAblations(dataset, mode, metric) {
        const completed = Object.values(results.ablations).filter((run) => run.status === "complete").length;
        const reference = results.ablations.joint_control.modes[mode]?.[dataset];
        byId("ablation-progress").textContent = `${completed} / 4 已评测`;
        byId("ablation-metric").textContent = metric;
        byId("ablation-caption").textContent = reference
            ? `${modeNames[mode]} · 差值相对采用相同学习率的完整联合 RL 对照。`
            : `${modeNames[mode]} · 同学习率对照完成评测后显示差值。`;
        byId("ablation-body").replaceChildren(...Object.entries(ablationNames).map(([key, label]) => {
            const run = results.ablations[key];
            const score = run.modes[mode]?.[dataset];
            const delta = scoreDelta(score && reference && key !== "joint_control"
                ? score.mean_score - reference.mean_score : null, metric);
            const row = element("tr");
            const name = element("th", label);
            name.scope = "row";
            if (key === "joint_control") name.append(element("small", "（同学习率对照）"));
            const value = element("td", scoreValue(score?.mean_score, metric));
            value.className = "ablation-score";
            const change = element("td", delta.value + (delta.unit === "百分点" ? " 个百分点" : ""));
            change.className = "ablation-delta";
            change.dataset.trend = delta.trend;
            const tokens = element("td", score ? number.format(score.mean_acquisition_tokens) : "—");
            const status = element("td");
            const badge = element("span", statusText(run));
            badge.className = "run-status";
            badge.dataset.status = run.status;
            if (run.optimizer_steps != null) badge.title = `有效参数更新 ${run.optimizer_steps} 次`;
            status.append(badge);
            row.append(name, value, change, tokens, status);
            return row;
        }));
    }

    function render() {
        if (!results) return;
        const dataset = datasets.querySelector("input:checked").value;
        const mode = modes.querySelector("input:checked").value;
        const info = results.datasets[dataset];
        const sft = results.models.sft[mode][dataset];
        const rl = results.models.joint_rl[mode][dataset];
        const sampleCount = sft?.requests ?? rl?.requests ?? results.baselines.find((row) => row.dataset === dataset)?.num_samples;
        const scope = byId("scope-label");
        scope.textContent = `${number.format(results.queries ?? 0)} 道留出题 · 4 个数据集`;
        scope.hidden = results.queries == null;
        drawScores([
            ...staticBaselines(dataset),
            {label: modelNames.sft, kind: "sft", score: sft?.mean_score},
            {label: modelNames.joint_rl, kind: "rl", score: rl?.mean_score},
        ], info, sampleCount);
        drawSummary(sft, rl, info, mode);
        drawAblations(dataset, mode, info.metric);
    }

    async function refreshResults() {
        const status = byId("results-status");
        refresh.disabled = true;
        exportButton.disabled = true;
        byId("refresh-label").textContent = "正在读取";
        status.hidden = Boolean(results);
        status.dataset.state = "";
        status.textContent = "正在读取已保存的评测结果…";
        try {
            results = await request("/api/results");
            render();
            status.hidden = true;
            byId("results-dashboard").hidden = false;
        } catch (error) {
            status.dataset.state = "error";
            status.textContent = error instanceof TypeError ? "连接中断，请检查服务后刷新。" : error.message;
            status.hidden = false;
        } finally {
            byId("refresh-label").textContent = "刷新结果";
            refresh.disabled = false;
            exportButton.disabled = !results;
        }
    }

    datasets.addEventListener("change", render);
    modes.addEventListener("change", render);
    refresh.addEventListener("click", () => { void refreshResults(); });
    exportButton.addEventListener("click", async () => {
        const dataset = datasets.querySelector("input:checked").value;
        const mode = modes.querySelector("input:checked").value;
        refresh.disabled = true;
        try {
            await exportPage(`实验结果-${results.datasets[dataset].label}-${modeNames[mode].replace(/\s+/g, "")}.png`, 960);
        } finally {
            refresh.disabled = false;
        }
    });
    void refreshResults();
})();
