(() => {
    "use strict";

    const {byId, loadMode, request, showMode, exportPage} = window.ActICLDemo;
    const question = byId("question");
    const fileInput = byId("image-input");
    const conversation = byId("conversation");
    const mainScroll = byId("main-scroll");
    const send = byId("send");
    const sendLabel = byId("send-label");
    const notice = byId("notice");
    const maxImageBytes = 4 * 1024 * 1024;
    const historyMessages = 9;
    const acceptedImages = new Set(["image/png", "image/jpeg", "image/webp"]);
    const turns = [];
    let attachment = null;
    let sending = false;
    let loadingImage = false;
    let mode = null;

    function showNotice(text = "") {
        notice.textContent = text;
        notice.hidden = !text;
    }

    function updateControls() {
        const locked = sending || loadingImage;
        send.disabled = locked || (!question.value.trim() && !attachment);
        sendLabel.textContent = sending ? "发送中" : "发送";
        question.readOnly = sending;
        for (const id of ["upload", "new-chat", "text-example", "image-example", "remove-image"]) {
            byId(id).disabled = locked;
        }
    }

    function setAttachment(value) {
        attachment = value;
        byId("attachment").hidden = !value;
        if (value) {
            byId("attachment-preview").src = value.data;
            byId("attachment-name").textContent = value.name;
        } else {
            byId("attachment-preview").removeAttribute("src");
            byId("attachment-name").textContent = "";
            fileInput.value = "";
        }
        updateControls();
    }

    function readImage(file) {
        if (!acceptedImages.has(file.type)) {
            return Promise.reject(new Error("请选择 PNG、JPG 或 WebP 图片。"));
        }
        if (file.size > maxImageBytes) {
            return Promise.reject(new Error("图片需小于或等于 4 MB。"));
        }
        return new Promise((resolve, reject) => {
            const reader = new FileReader();
            reader.onload = () => resolve({data: reader.result, name: file.name});
            reader.onerror = () => reject(new Error("图片无法读取，请重试。"));
            reader.readAsDataURL(file);
        });
    }

    async function attachImage(loadFile, draftQuestion) {
        if (sending || loadingImage) return;
        loadingImage = true;
        updateControls();
        showNotice();
        try {
            setAttachment(await readImage(await loadFile()));
            if (draftQuestion) question.value = draftQuestion;
        } catch (error) {
            showNotice(error.message);
        } finally {
            fileInput.value = "";
            loadingImage = false;
            updateControls();
            question.focus();
        }
    }

    function messageNode(turn) {
        const item = document.createElement("article");
        item.className = `message ${turn.role}`;
        const avatar = document.createElement("span");
        avatar.className = "message-avatar";
        avatar.setAttribute("aria-hidden", "true");
        avatar.textContent = turn.role === "user" ? "你" : "Q";
        const content = document.createElement("div");
        content.className = "message-content";
        const byline = document.createElement("span");
        byline.className = "message-byline";
        byline.textContent = turn.role === "user" ? "你" : (turn.mode === "preview" ? "模拟回复" : "Qwen2.5-VL");
        const bubble = document.createElement("div");
        bubble.className = "message-bubble";
        if (turn.image) {
            const image = document.createElement("img");
            image.src = turn.image;
            image.alt = "随问题发送的图片";
            image.addEventListener("load", scrollToLatest, {once: true});
            bubble.append(image);
        }
        const text = document.createElement("p");
        text.textContent = turn.text;
        bubble.append(text);
        content.append(byline, bubble);
        item.append(avatar, content);
        return item;
    }

    function scrollToLatest() {
        mainScroll.scrollTop = mainScroll.scrollHeight;
    }

    function renderConversation() {
        const elements = turns.map(messageNode);
        if (sending) {
            elements.push(messageNode({
                role: "pending", mode,
                text: mode === "live" ? "正在生成回答…" : "正在处理预览请求…",
            }));
        }
        conversation.replaceChildren(...elements);
        conversation.hidden = elements.length === 0;
        byId("empty-state").hidden = !conversation.hidden;
        scrollToLatest();
    }

    byId("export-screenshot").addEventListener("click", () => {
        const timestamp = new Date().toISOString().slice(0, 19).replace(/:/g, "-");
        void exportPage(`自由问答-${timestamp}Z.png`);
    });
    byId("text-example").addEventListener("click", () => {
        question.value = "能用一个生活中的例子解释什么是多模态问答吗？";
        setAttachment(null);
        showNotice();
        question.focus();
    });
    byId("image-example").addEventListener("click", () => {
        void attachImage(async () => {
            const response = await fetch("/assets/example.png");
            if (!response.ok) throw new Error("示例图片暂时无法读取，可上传自己的图片。");
            return new File([await response.blob()], "皮划艇示例.png", {type: "image/png"});
        }, "这张图片里发生了什么？");
    });
    byId("upload").addEventListener("click", () => fileInput.click());
    fileInput.addEventListener("change", () => {
        const file = fileInput.files[0];
        if (file) void attachImage(() => file);
    });
    byId("remove-image").addEventListener("click", () => {
        setAttachment(null);
        showNotice();
        question.focus();
    });
    byId("new-chat").addEventListener("click", () => {
        turns.length = 0;
        question.value = "";
        setAttachment(null);
        showNotice();
        renderConversation();
        question.focus();
    });
    question.addEventListener("input", updateControls);
    question.addEventListener("keydown", (event) => {
        if (event.key === "Enter" && !event.shiftKey && !event.isComposing && event.keyCode !== 229) {
            event.preventDefault();
            if (!send.disabled) byId("composer").requestSubmit();
        }
    });

    byId("composer").addEventListener("submit", async (event) => {
        event.preventDefault();
        const text = question.value.trim();
        if (sending || loadingImage || (!text && !attachment)) return;
        showNotice();
        sending = true;
        const userTurn = {role: "user", text: text || "请描述这张图片。"};
        if (attachment) userTurn.image = attachment.data;
        turns.push(userTurn);
        updateControls();
        renderConversation();
        try {
            const result = await request("/api/chat", {
                method: "POST",
                headers: {"Content-Type": "application/json"},
                body: JSON.stringify({messages: turns.slice(-historyMessages)}),
            });
            mode = result.mode;
            showMode(result.mode);
            turns.push({role: "assistant", text: result.reply, mode: result.mode});
            question.value = "";
            setAttachment(null);
        } catch (error) {
            turns.pop();
            showNotice(error instanceof TypeError ? "连接中断，请检查预览服务是否运行。" : error.message);
        } finally {
            sending = false;
            updateControls();
            renderConversation();
            question.focus();
        }
    });

    void loadMode().then((value) => { mode = value; });
})();
