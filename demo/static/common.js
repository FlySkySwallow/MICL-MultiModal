(() => {
    "use strict";

    const byId = (id) => document.getElementById(id);

    function showMode(mode) {
        byId("mode-pill").dataset.mode = mode;
        byId("mode-label").textContent = {
            live: "真实模式",
            preview: "模拟模式",
            offline: "连接不可用",
        }[mode];
        byId("mode-pill").title = mode === "preview" ? "模拟回复或已有评测回放，无模型推理" : "";
    }

    async function request(url, options) {
        const response = await fetch(url, options);
        let result;
        try {
            result = await response.json();
        } catch {
            throw new Error(response.ok ? "服务返回的数据无法读取，请重试。" : `服务请求失败（HTTP ${response.status}），请重试。`);
        }
        if (!response.ok) throw new Error(result.error || "请求失败，请重试。");
        return result;
    }

    async function loadMode() {
        try {
            const status = await request("/api/status");
            showMode(status.mode);
            return status.mode;
        } catch {
            showMode("offline");
            return "offline";
        }
    }

    async function exportPage(filename, minWidth = 0) {
        const button = byId("export-screenshot");
        const error = byId("export-error");
        const wasDisabled = button.disabled;
        const layout = document.querySelector(".layout");
        button.disabled = true;
        button.textContent = "导出中…";
        error.hidden = true;
        try {
            const canvas = await window.html2canvas(layout, {
                logging: false,
                scale: Math.min(window.devicePixelRatio, 2),
                windowWidth: Math.max(window.innerWidth, minWidth),
                async onclone(cloned) {
                    const snapshot = cloned.querySelector(".layout");
                    const headerHeight = snapshot.querySelector(".topbar").getBoundingClientRect().height;
                    snapshot.classList.add("screenshot-layout");
                    snapshot.style.setProperty("--screenshot-header-height", `${headerHeight}px`);
                    for (const scroll of snapshot.querySelectorAll(".main-scroll, .ablation-scroll")) {
                        scroll.scrollTo(0, 0);
                    }
                    for (const control of snapshot.querySelectorAll("button:disabled, select:disabled, fieldset:disabled")) {
                        control.disabled = false;
                    }
                    const images = Array.from(snapshot.querySelectorAll("img")).filter(
                        (image) => !image.closest("[hidden], details:not([open])"),
                    );
                    await Promise.all(images.map((image) => image.decode()));
                },
            });
            const blob = await new Promise((resolve) => canvas.toBlob(resolve, "image/png"));
            if (!blob) throw new Error("Screenshot PNG encoding failed");
            const url = URL.createObjectURL(blob);
            const link = document.createElement("a");
            link.href = url;
            link.download = filename;
            document.body.append(link);
            link.click();
            link.remove();
            setTimeout(() => URL.revokeObjectURL(url), 30000);
        } catch {
            error.textContent = "截图导出失败，请确认页面内容已加载后重试。";
            error.hidden = false;
        } finally {
            button.disabled = wasDisabled;
            button.textContent = "导出截图";
        }
    }

    window.ActICLDemo = Object.freeze({byId, showMode, request, loadMode, exportPage});
})();
