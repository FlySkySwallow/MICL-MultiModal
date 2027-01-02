(() => {
    "use strict";

    const {byId, loadMode, request, exportPage} = window.ActICLDemo;
    const datasetOptions = byId("dataset-options");
    const strategy = byId("strategy");
    const count = byId("example-count");
    const answerButton = byId("answer-button");
    const exportButton = byId("export-screenshot");
    const exportError = byId("export-error");
    const questionStatus = byId("question-status");
    const report = byId("report");
    const reportStatus = byId("report-status");
    const reportContent = byId("report-content");
    const reportSource = byId("report-source");
    const notes = {
        adaptive: "模型在预算内决定保留多少条示例，可能直接作答。",
        fixed: "模型检索并筛选示例，只有保留指定数量才能提交。",
        retrieve: "从该题的候选库取相似度最高的示例，然后用底座作答。",
        random: "用固定种子从该题的候选库抽取示例，然后用底座作答。",
        none: "只将题目和图像交给底座作答。",
    };
    let query = null;
    let mode = null;
    let phase = null;

    function element(tag, text) {
        const node = document.createElement(tag);
        if (text !== undefined) node.textContent = text;
        return node;
    }

    function updateControls() {
        const locked = phase !== null;
        datasetOptions.disabled = locked;
        byId("draw-question").disabled = locked;
        strategy.disabled = locked;
        count.disabled = locked;
        answerButton.disabled = locked || query === null;
        byId("answer-button-label").textContent = phase === "answering" ? "答题中…" : "开始作答";
        exportButton.disabled = locked || query === null;
    }

    function selectedConfig() {
        const value = strategy.value;
        return {
            strategy: value,
            count: value === "adaptive" ? null : (value === "none" ? 0 : Number(count.value)),
        };
    }

    function updateSettings() {
        const {strategy: value, count: examples} = selectedConfig();
        const active = value === "adaptive" || value === "fixed";
        byId("count-field").hidden = value === "adaptive" || value === "none";
        byId("strategy-note").textContent = notes[value];
        byId("settings-model").textContent = active ? "ActICL · 联合 RL" : "Qwen2.5-VL-7B";
        byId("settings-metric").textContent = query?.metric || "—";
        const replayNote = byId("replay-note");
        replayNote.hidden = mode !== "preview";
        replayNote.textContent = examples === null || examples === 0 || examples === 4
            ? "此设置优先回放同题的离线评测结果。"
            : "此数量在模拟模式下使用参考答案演示，得分留空。";
    }

    function setReportStatus(text, state = "") {
        reportStatus.textContent = text;
        reportStatus.dataset.state = state;
        reportStatus.hidden = false;
        reportSource.hidden = true;
        reportContent.hidden = true;
    }

    function resetReport() {
        exportError.hidden = true;
        setReportStatus("作答后，这里会显示答案、得分、所用示例和工具记录。");
    }

    function showQuestion(row) {
        const [body, options] = row.question.split(/\nOptions:\s*\n/, 2);
        const list = byId("problem-options");
        const items = options?.split("\n").map((line) => line.match(/^[A-Z]\.\s+(.+)/)?.[1]).filter(Boolean) || [];
        byId("problem-id").textContent = row.id.split(":").at(-1);
        byId("problem-question").textContent = body;
        list.replaceChildren(...items.map((text) => element("li", text)));
        list.hidden = items.length === 0;
        const image = byId("problem-image");
        image.parentElement.dataset.dataset = row.dataset;
        image.src = row.image_url;
        questionStatus.hidden = true;
        byId("question-card").hidden = false;
    }

    async function drawQuestion() {
        if (phase) return;
        const dataset = datasetOptions.querySelector("input:checked").value;
        const params = new URLSearchParams({dataset});
        if (query?.dataset === dataset) params.set("exclude", query.id);
        query = null;
        phase = "drawing";
        byId("question-card").hidden = true;
        questionStatus.hidden = false;
        questionStatus.textContent = "正在抽题…";
        questionStatus.dataset.state = "busy";
        resetReport();
        updateSettings();
        updateControls();
        try {
            query = await request(`/api/dataset-sample?${params}`);
            showQuestion(query);
        } catch (error) {
            questionStatus.dataset.state = "error";
            questionStatus.textContent = error instanceof TypeError ? "无法连接服务，请重试。" : error.message;
        } finally {
            phase = null;
            updateSettings();
            updateControls();
        }
    }

    function labelScore(metric) {
        if (metric.score === null) return "—";
        if (metric.label === "CIDEr") return metric.score.toFixed(4);
        if (metric.label === "精确匹配") return `${metric.score} / 1`;
        return `${(metric.score * 100).toFixed(1)}%`;
    }

    function displayNumber(value) {
        return value === null ? "—" : value.toLocaleString("zh-CN");
    }

    function sameQuestionExamples(result) {
        if (result.source === "mock" || result.query.dataset !== "scienceqa") return 0;
        const normalize = (text) => text.normalize("NFKC").toLowerCase().trim().replace(/\s+/g, " ");
        const stem = (text) => normalize(text.split(/\nOptions:\s*\n/, 1)[0]);
        const question = stem(result.query.question);
        const references = new Set(result.references.map(normalize));
        return result.examples.filter((example) => example.dataset === "scienceqa" &&
            stem(example.question) === question && references.has(normalize(example.answer))).length;
    }

    function showExamples(examples, missingText) {
        const list = byId("example-list");
        if (!examples.length) {
            const placeholder = element("p", missingText);
            placeholder.className = "detail-empty";
            list.replaceChildren(placeholder);
            return;
        }
        list.replaceChildren(...examples.map((example) => {
            const item = element("article");
            item.className = "retained-example";
            const image = element("img");
            image.src = example.image_url;
            image.alt = "";
            image.loading = "lazy";
            const text = element("div");
            text.append(element("p", example.question), element("small", `参考：${example.answer}`));
            item.append(image, text);
            return item;
        }));
    }

    function stepLabel(step) {
        const action = step.call?.name;
        const result = step.result || {};
        if (!step.ok) return `${action || "解析动作"}未通过校验 · ${step.error || "无效调用"}`;
        if (action === "search") return `检索候选 · 返回 ${result.previews?.length || 0} 条预览`;
        if (action === "read") return `读取示例 · 编号 ${result.acquired ?? step.call.arguments.index}`;
        if (action === "curate") return `筛选示例 · 保留 ${result.retained?.length || 0} 条`;
        if (action === "solve") return "提交答题上下文";
        return action || "执行动作";
    }

    function showSteps(steps, missingText) {
        const list = byId("step-list");
        if (!steps.length) {
            const placeholder = element("li", missingText);
            placeholder.className = "detail-empty";
            list.replaceChildren(placeholder);
            return;
        }
        list.replaceChildren(...steps.map((step) => {
            const item = element("li", stepLabel(step));
            const tokens = element("span", `${step.input_tokens + step.output_tokens} token`);
            tokens.className = "trace-tokens";
            item.append(tokens);
            return item;
        }));
    }

    function showReport(result) {
        const {source, resources, configuration, metric} = result;
        const isMock = source === "mock";
        const failed = result.finish_reason === "budget_failure";
        const sourceNames = {live: "现场推理", replay: "历史评测回放", mock: "模拟回答"};
        reportStatus.hidden = true;
        reportSource.hidden = false;
        reportSource.textContent = sourceNames[source];
        reportSource.dataset.source = source;
        reportContent.hidden = false;
        byId("predicted-title").textContent = isMock ? "参考答案示意" : "模型回答";
        byId("predicted-answer").textContent = failed ? "未在预算内提交符合要求的上下文。" :
            (result.answer || "本次没有生成文本。");
        byId("reference-answers").replaceChildren(...result.references.map((text) => element("li", text)));

        const caption = [];
        if (source === "replay") caption.push("本报告复用相同题目和配置的离线评测记录。");
        if (isMock) caption.push("该配置没有历史记录，使用参考答案演示报告结构。");
        if (failed) caption.push("预算未完成，按全量评测口径记 0 分。");
        caption.push(`${configuration.model} · ${configuration.label.replace(/^ActICL /, "")}` +
            (configuration.count === null ? "" : ` · ${configuration.count} 条`));
        if (resources.context_tokens !== null) caption.push(`上下文 ${displayNumber(resources.context_tokens)} token`);
        if (resources.answer_output_tokens !== null) caption.push(`答案 ${displayNumber(resources.answer_output_tokens)} token`);
        byId("report-caption").textContent = caption.join("　");
        const overlapping = sameQuestionExamples(result);
        const overlapNote = byId("overlap-note");
        overlapNote.hidden = overlapping === 0;
        overlapNote.textContent = overlapping === 0 ? "" :
            `有 ${overlapping} 条保留示例与待答题的题干和参考答案一致。示例已经给出正确答案，请结合这一点解读本次得分。`;

        const rejected = resources.calls === null ? "—" : `${resources.rejected} / ${resources.calls}`;
        byId("report-metrics").replaceChildren(...[
            [metric.label, labelScore(metric)],
            ["保留示例", displayNumber(resources.retained)],
            ["获取 token", displayNumber(resources.acquisition_tokens)],
            ["工具被拒 / 总调用", rejected],
        ].map(([name, value]) => {
            const statistic = element("div");
            statistic.append(element("dt", name), element("dd", value));
            return statistic;
        }));
        const examples = byId("used-examples");
        examples.open = result.examples.length > 0;
        examples.querySelector("summary").textContent = `保留的示例（${displayNumber(resources.retained)}）`;
        const trace = byId("tool-trace");
        trace.open = failed;
        trace.querySelector("summary").textContent = `工具调用记录（${displayNumber(resources.calls)}）`;
        showExamples(result.examples, isMock && resources.retained === null ? "模拟回答没有实际执行选例。" : "本次未保留示例。");
        showSteps(result.steps, isMock ? "模拟回答没有执行工具调用。" :
            (failed ? "本次在执行工具调用前就已超过预算。" : "本次未调用选例工具。"));
        report.focus({preventScroll: true});
        const scroll = report.closest(".main-scroll");
        scroll.scrollTop += report.getBoundingClientRect().top - scroll.getBoundingClientRect().top - 12;
    }

    async function exportScreenshot() {
        if (!query || phase) return;
        const {strategy: selected, count: quantity} = selectedConfig();
        const label = strategy.selectedOptions[0].textContent.replace(/\s+/g, "");
        const method = selected === "fixed" ? `ActICL固定${quantity}条` :
            (quantity > 0 ? `${label}${quantity}条` : label);
        const filename = `${query.dataset_label}-${byId("problem-id").textContent}-${method}.png`;
        phase = "exporting";
        updateControls();
        try {
            await exportPage(filename);
        } finally {
            phase = null;
            updateControls();
        }
    }

    datasetOptions.addEventListener("change", () => { void drawQuestion(); });
    byId("draw-question").addEventListener("click", () => { void drawQuestion(); });
    exportButton.addEventListener("click", () => { void exportScreenshot(); });
    for (const setting of [strategy, count]) {
        setting.addEventListener("change", () => { updateSettings(); resetReport(); });
    }
    byId("dataset-form").addEventListener("submit", async (event) => {
        event.preventDefault();
        if (!query || phase) return;
        phase = "answering";
        updateControls();
        setReportStatus(mode === "live" ? "正在选例和作答，首次请求需要加载本地模型…" : "正在准备回答报告…", "busy");
        try {
            showReport(await request("/api/dataset-answer", {
                method: "POST",
                headers: {"Content-Type": "application/json"},
                body: JSON.stringify({query_id: query.id, ...selectedConfig()}),
            }));
        } catch (error) {
            setReportStatus(error instanceof TypeError ? "连接中断，请检查服务后重试。" : error.message, "error");
        } finally {
            phase = null;
            updateControls();
        }
    });

    void loadMode().then((value) => { mode = value; updateSettings(); });
    void drawQuestion();
})();
