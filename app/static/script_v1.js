let sessionDocs = [];
let selectedFilename = "";

// Focus Pomodoro Timer state
let pomoSeconds = 25 * 60;
let pomoInterval = null;

const SECTION_TITLES = {
    dashboard: "Study Hub & Document Library",
    summarizer: "Chapter-Wise PDF Summarizer",
    notes: "Smart Study Notes & Flashcards",
    quiz: "Practice Quiz Arena",
};

function switchSection(sectionId, btn) {
    document.querySelectorAll(".panel-section").forEach(el => el.classList.remove("active"));
    document.querySelectorAll(".nav-btn").forEach(el => el.classList.remove("active"));

    const target = document.getElementById(`section-${sectionId}`);
    if (target) target.classList.add("active");
    if (btn) btn.classList.add("active");

    const titleEl = document.getElementById("sectionTitle");
    if (titleEl && SECTION_TITLES[sectionId]) {
        titleEl.innerText = SECTION_TITLES[sectionId];
    }
}

function updatePomoDisplay() {
    const mins = String(Math.floor(pomoSeconds / 60)).padStart(2, "0");
    const secs = String(pomoSeconds % 60).padStart(2, "0");
    const display = document.getElementById("pomoDisplay");
    if (display) display.innerText = `${mins}:${secs}`;
}

function togglePomodoro() {
    const btn = document.getElementById("pomoToggleBtn");
    const mode = document.getElementById("pomoMode");
    if (pomoInterval) {
        clearInterval(pomoInterval);
        pomoInterval = null;
        btn.innerText = "Resume";
        return;
    }
    btn.innerText = "Pause";
    pomoInterval = setInterval(() => {
        if (pomoSeconds > 0) {
            pomoSeconds -= 1;
            updatePomoDisplay();
        } else {
            clearInterval(pomoInterval);
            pomoInterval = null;
            btn.innerText = "Start";
            if (mode) mode.innerText = "Break Time!";
        }
    }, 1000);
}

function resetPomodoro() {
    clearInterval(pomoInterval);
    pomoInterval = null;
    pomoSeconds = 25 * 60;
    updatePomoDisplay();
    const btn = document.getElementById("pomoToggleBtn");
    const mode = document.getElementById("pomoMode");
    if (btn) btn.innerText = "Start";
    if (mode) mode.innerText = "25m Study";
}

function setLoadingStatus(el, text) {
    el.innerHTML = `<span class="inline-spinner"></span><span></span>`;
    el.querySelector("span:last-child").innerText = text;
    el.style.color = "#38bdf8";
}

function syncDocSelection(filename) {
    selectedFilename = filename || "";
    ["globalDocSelect", "summaryDocSelect", "notesDocSelect", "quizDocSelect"].forEach(id => {
        const el = document.getElementById(id);
        if (el && el.value !== selectedFilename) {
            el.value = selectedFilename;
        }
    });
    renderDocumentSelection();
}

function onGlobalDocChange(filename) {
    syncDocSelection(filename);
}

function renderDocumentSelection() {
    const doc = sessionDocs.find(d => d.name === selectedFilename);

    document.querySelectorAll(".doc-item").forEach(el => {
        el.classList.toggle("selected", el.dataset.name === selectedFilename);
    });

    document.getElementById("metaName").innerText = doc ? doc.name : "—";
    document.getElementById("metaType").innerText = doc ? (doc.file_type || "FILE") : "—";
    document.getElementById("metaPages").innerText = doc && doc.pages ? doc.pages : "—";
    document.getElementById("metaSize").innerText =
        doc && doc.size_kb !== null && doc.size_kb !== undefined ? `${doc.size_kb} KB` : "—";
    document.getElementById("metaStatus").innerText = doc
        ? (doc.indexed ? "Indexed" : "Not Indexed")
        : "—";
    document.getElementById("metaChunks").innerText = doc ? doc.chunks : "—";

    const previewBox = document.getElementById("previewContainer");
    const previewTitle = document.getElementById("previewFilename");

    if (!doc) {
        previewTitle.innerText = "Select an uploaded PDF";
        previewBox.innerHTML = `<div class="preview-empty">Upload and select a PDF to read it right inside your workspace.</div>`;
        return;
    }

    previewTitle.innerText = doc.name;
    if ((doc.file_type || "").toUpperCase() === "PDF") {
        previewBox.innerHTML = `<iframe src="/files/${encodeURIComponent(doc.name)}"></iframe>`;
    } else {
        previewBox.innerHTML = `<div class="preview-empty">Inline preview is available for PDF files. Selected: ${doc.name}</div>`;
    }
}

function populateDocDropdowns() {
    const selectors = ["globalDocSelect", "summaryDocSelect", "notesDocSelect", "quizDocSelect"];

    if (sessionDocs.length > 0 && !sessionDocs.some(d => d.name === selectedFilename)) {
        selectedFilename = sessionDocs[0].name;
    } else if (sessionDocs.length === 0) {
        selectedFilename = "";
    }

    selectors.forEach(id => {
        const el = document.getElementById(id);
        if (!el) return;
        el.innerHTML = "";

        if (sessionDocs.length === 0) {
            const opt = document.createElement("option");
            opt.value = "";
            opt.innerText = "No document uploaded";
            el.appendChild(opt);
            return;
        }

        sessionDocs.forEach(doc => {
            const opt = document.createElement("option");
            opt.value = doc.name;
            opt.innerText = doc.name;
            el.appendChild(opt);
        });
        el.value = selectedFilename;
    });

    renderDocumentSelection();
}

async function loadDocuments() {
    const summaryEl = document.getElementById("docSummary");
    const listEl = document.getElementById("docList");
    const sidebarStats = document.getElementById("sidebarSummary");
    if (!summaryEl || !listEl) return;

    try {
        const response = await fetch("/documents");
        if (!response.ok) throw new Error(`HTTP ${response.status}`);
        const data = await response.json();
        sessionDocs = data.documents || [];

        summaryEl.innerText =
            `Uploaded Files: ${data.total_files} | FAISS Indexed: ${data.indexed_files} | Total Chunks: ${data.total_chunks}`;
        if (sidebarStats) {
            sidebarStats.innerText =
                `Files: ${data.total_files} · Indexed: ${data.indexed_files} · Chunks: ${data.total_chunks}`;
        }

        listEl.innerHTML = "";
        if (sessionDocs.length === 0) {
            const emptyMsg = document.createElement("div");
            emptyMsg.className = "doc-size";
            emptyMsg.innerText = "No documents uploaded yet.";
            listEl.appendChild(emptyMsg);
        } else {
            sessionDocs.forEach(doc => {
                const row = document.createElement("div");
                row.className = "doc-item";
                row.dataset.name = doc.name;
                row.onclick = () => syncDocSelection(doc.name);

                const meta = document.createElement("div");
                meta.className = "doc-meta";

                const nameEl = document.createElement("span");
                nameEl.className = "doc-name";
                nameEl.innerText = doc.name;
                meta.appendChild(nameEl);

                const details = [];
                if (doc.pages) details.push(`${doc.pages} pages`);
                if (doc.size_kb !== null && doc.size_kb !== undefined) details.push(`${doc.size_kb} KB`);
                if (details.length > 0) {
                    const sizeEl = document.createElement("span");
                    sizeEl.className = "doc-size";
                    sizeEl.innerText = details.join(" · ");
                    meta.appendChild(sizeEl);
                }

                const badge = document.createElement("span");
                badge.className = doc.indexed ? "badge badge-indexed" : "badge badge-pending";
                badge.innerText = doc.indexed
                    ? `FAISS Indexed (${doc.chunks} chunks)`
                    : "Not Indexed";

                row.appendChild(meta);
                row.appendChild(badge);
                listEl.appendChild(row);
            });
        }

        populateDocDropdowns();
    } catch (error) {
        summaryEl.innerText = "Unable to load uploaded documents.";
    }
}

async function uploaddocument() {
    const fileInput = document.getElementById("pdfFile");
    const status = document.getElementById("uploadStatus");
    const btn = document.getElementById("btnUpload");

    if (fileInput.files.length === 0) {
        status.innerText = "Please select at least one file.";
        status.style.color = "#f87171";
        return;
    }

    btn.disabled = true;
    setLoadingStatus(status, "Uploading, chunking, and building FAISS index...");

    try {
        let lastUploaded = "";
        for (let i = 0; i < fileInput.files.length; i++) {
            const formData = new FormData();
            formData.append("file", fileInput.files[i]);
            lastUploaded = fileInput.files[i].name;

            const response = await fetch("/upload", { method: "POST", body: formData });
            const data = await response.json();

            if (!response.ok) {
                status.innerText = data.detail || "Upload failed.";
                status.style.color = "#f87171";
                return;
            }
        }

        status.innerText = "Ready! Your document is uploaded and FAISS-indexed.";
        status.style.color = "#4ade80";
        selectedFilename = lastUploaded;
        await loadDocuments();
    } catch (error) {
        status.innerText = "Server error during upload.";
        status.style.color = "#f87171";
    } finally {
        btn.disabled = false;
    }
}

function makeDownloadHeader(titleText, downloadUrl, downloadFilename, extraButton = null) {
    const header = document.createElement("div");
    header.className = "output-header";

    const h = document.createElement("h2");
    h.style.margin = "0";
    h.innerText = titleText;

    const actions = document.createElement("div");
    actions.className = "output-actions";

    if (extraButton) actions.appendChild(extraButton);

    const link = document.createElement("a");
    link.href = downloadUrl;
    link.download = downloadFilename;
    link.className = "primary-btn download-btn";
    link.innerText = "Download PDF";

    actions.appendChild(link);
    header.appendChild(h);
    header.appendChild(actions);
    return header;
}

function makeOutputBlock(heading, textContent, listItems = null) {
    const block = document.createElement("div");
    block.className = "output-block";

    const h3 = document.createElement("h3");
    h3.innerText = heading;
    block.appendChild(h3);

    if (textContent) {
        const p = document.createElement("p");
        p.innerText = textContent;
        block.appendChild(p);
    }

    if (Array.isArray(listItems) && listItems.length > 0) {
        const ul = document.createElement("ul");
        listItems.forEach(item => {
            const li = document.createElement("li");
            li.innerText = item;
            ul.appendChild(li);
        });
        block.appendChild(ul);
    }

    return block;
}

async function runSummarizer() {
    const filename = document.getElementById("summaryDocSelect").value;
    const status = document.getElementById("summaryStatus");
    const out = document.getElementById("summaryResult");
    const btn = document.getElementById("btnSummarize");

    if (!filename) {
        status.innerText = "Please upload and select a document first.";
        status.style.color = "#f87171";
        return;
    }

    btn.disabled = true;
    setLoadingStatus(status, `Reading ${filename} and building chapter-wise summary PDF...`);
    out.innerHTML = "";

    try {
        const resp = await fetch("/tools/summarize", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ filename }),
        });
        const res = await resp.json();
        if (!resp.ok) throw new Error(res.detail || "Failed to generate summary.");

        const d = res.data || {};
        const copyBtn = document.createElement("button");
        copyBtn.className = "secondary-btn";
        copyBtn.innerText = "Copy Summary";
        copyBtn.onclick = () => {
            const txt = [
                d.title || "",
                d.overall_summary || "",
                ...(d.key_takeaways || []).map(t => `- ${t}`),
            ].join("\n\n");
            navigator.clipboard.writeText(txt);
            copyBtn.innerText = "Copied!";
            setTimeout(() => (copyBtn.innerText = "Copy Summary"), 1500);
        };

        const card = document.createElement("div");
        card.className = "card";
        card.appendChild(
            makeDownloadHeader(d.title || `Summary: ${res.source}`, res.download_url, res.download_filename, copyBtn)
        );
        if (d.overall_summary) {
            card.appendChild(makeOutputBlock("Overall Summary", d.overall_summary));
        }
        (d.sections || []).forEach(sec => {
            card.appendChild(
                makeOutputBlock(sec.heading || "Section", sec.summary || "", sec.key_points || [])
            );
        });
        if (Array.isArray(d.important_concepts) && d.important_concepts.length > 0) {
            const conceptLines = d.important_concepts.map(c =>
                typeof c === "string" ? c : `${c.concept}: ${c.explanation}`
            );
            card.appendChild(makeOutputBlock("Important Concepts", "", conceptLines));
        }
        if (Array.isArray(d.key_takeaways) && d.key_takeaways.length > 0) {
            card.appendChild(makeOutputBlock("Key Takeaways", "", d.key_takeaways));
        }
        out.appendChild(card);

        status.innerText = `Summary PDF ready! (${res.model_used || "AI"})`;
        status.style.color = "#4ade80";
    } catch (err) {
        status.innerText = `Error: ${err.message}`;
        status.style.color = "#f87171";
    } finally {
        btn.disabled = false;
    }
}

async function runNotes() {
    const filename = document.getElementById("notesDocSelect").value;
    const status = document.getElementById("notesStatus");
    const out = document.getElementById("notesResult");
    const btn = document.getElementById("btnNotes");

    if (!filename) {
        status.innerText = "Please upload and select a document first.";
        status.style.color = "#f87171";
        return;
    }

    btn.disabled = true;
    setLoadingStatus(status, `Creating study notes & flashcards for ${filename}...`);
    out.innerHTML = "";

    try {
        const resp = await fetch("/tools/notes", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ filename }),
        });
        const res = await resp.json();
        if (!resp.ok) throw new Error(res.detail || "Failed to generate notes.");

        const d = res.data || {};
        const card = document.createElement("div");
        card.className = "card";
        card.appendChild(
            makeDownloadHeader(d.title || `Study Notes: ${res.source}`, res.download_url, res.download_filename)
        );

        (d.topics || []).forEach(t => {
            card.appendChild(
                makeOutputBlock(t.topic || "Topic", t.summary || "", t.bullet_points || [])
            );
        });

        // Interactive Definition Flashcards
        if (Array.isArray(d.definitions) && d.definitions.length > 0) {
            const defBlock = document.createElement("div");
            defBlock.className = "output-block";
            const dh = document.createElement("h3");
            dh.innerText = "Active Recall Flashcards (Click to Reveal Definition)";
            defBlock.appendChild(dh);

            const fcGrid = document.createElement("div");
            fcGrid.className = "flashcard-grid";

            d.definitions.forEach(item => {
                const fc = document.createElement("div");
                fc.className = "flashcard";
                fc.onclick = () => fc.classList.toggle("revealed");

                const inner = document.createElement("div");
                inner.className = "flashcard-inner";

                const front = document.createElement("div");
                front.className = "flashcard-front";
                const term = document.createElement("div");
                term.className = "flashcard-term";
                term.innerText = typeof item === "string" ? item : item.term;
                const hint = document.createElement("div");
                hint.className = "flashcard-hint";
                hint.innerText = "Click to flip in 3D";
                front.appendChild(term);
                front.appendChild(hint);

                const back = document.createElement("div");
                back.className = "flashcard-back";
                const def = document.createElement("div");
                def.className = "flashcard-def";
                def.innerText = typeof item === "string" ? "" : item.definition;
                back.appendChild(def);

                inner.appendChild(front);
                inner.appendChild(back);
                fc.appendChild(inner);
                fcGrid.appendChild(fc);
            });
            defBlock.appendChild(fcGrid);
            card.appendChild(defBlock);
        }

        if (Array.isArray(d.important_formulas) && d.important_formulas.length > 0) {
            const fBlock = document.createElement("div");
            fBlock.className = "output-block";
            const fh = document.createElement("h3");
            fh.innerText = "Important Formulas & Equations";
            fBlock.appendChild(fh);

            d.important_formulas.forEach(f => {
                const name = document.createElement("p");
                name.style.fontWeight = "600";
                name.innerText = f.name || "Formula";
                fBlock.appendChild(name);

                if (f.formula) {
                    const code = document.createElement("div");
                    code.className = "formula-box";
                    code.innerText = f.formula;
                    fBlock.appendChild(code);
                }
                if (f.explanation) {
                    const exp = document.createElement("p");
                    exp.innerText = f.explanation;
                    fBlock.appendChild(exp);
                }
            });
            card.appendChild(fBlock);
        }

        if (Array.isArray(d.important_questions) && d.important_questions.length > 0) {
            const qBlock = document.createElement("div");
            qBlock.className = "output-block";
            const qh = document.createElement("h3");
            qh.innerText = "Revision Questions (Self-Test)";
            qBlock.appendChild(qh);

            d.important_questions.forEach((q, i) => {
                const p = document.createElement("p");
                p.style.marginBottom = "4px";
                p.style.fontWeight = "600";
                p.innerText = `Q${i + 1}. ${typeof q === "string" ? q : q.question}`;
                qBlock.appendChild(p);

                if (typeof q === "object" && q.hint) {
                    const toggleBtn = document.createElement("button");
                    toggleBtn.className = "hint-toggle-btn";
                    toggleBtn.innerText = "Reveal Answer Point";

                    const hintEl = document.createElement("div");
                    hintEl.className = "hint-text";
                    hintEl.innerText = q.hint;

                    toggleBtn.onclick = () => {
                        const open = hintEl.style.display === "block";
                        hintEl.style.display = open ? "none" : "block";
                        toggleBtn.innerText = open ? "Reveal Answer Point" : "Hide Answer Point";
                    };
                    qBlock.appendChild(toggleBtn);
                    qBlock.appendChild(hintEl);
                }
            });
            card.appendChild(qBlock);
        }

        out.appendChild(card);
        status.innerText = `Study Notes PDF ready! (${res.model_used || "AI"})`;
        status.style.color = "#4ade80";
    } catch (err) {
        status.innerText = `Error: ${err.message}`;
        status.style.color = "#f87171";
    } finally {
        btn.disabled = false;
    }
}

function renderQuizArena(res) {
    const out = document.getElementById("quizResult");
    out.innerHTML = "";

    const d = res.data || {};
    const questions = d.questions || [];
    const userAnswers = {};

    const card = document.createElement("div");
    card.className = "card";

    const resetBtn = document.createElement("button");
    resetBtn.className = "secondary-btn";
    resetBtn.innerText = "Reset Answers";
    resetBtn.onclick = () => renderQuizArena(res);

    card.appendChild(
        makeDownloadHeader(
            `${d.title || "Practice Quiz"} (${questions.length} MCQs)`,
            res.download_url,
            res.download_filename,
            resetBtn
        )
    );

    const scoreboard = document.createElement("div");
    scoreboard.className = "quiz-scoreboard";
    const stats = document.createElement("div");
    stats.className = "score-stats";
    stats.innerText = `Score: 0 / ${questions.length} (0 answered)`;
    const barWrap = document.createElement("div");
    barWrap.className = "score-bar-wrap";
    const barFill = document.createElement("div");
    barFill.className = "score-bar-fill";
    barWrap.appendChild(barFill);
    scoreboard.appendChild(stats);
    scoreboard.appendChild(barWrap);
    card.appendChild(scoreboard);

    function refreshScore() {
        const answeredCount = Object.keys(userAnswers).length;
        const correctCount = Object.values(userAnswers).filter(Boolean).length;
        const pct = questions.length > 0 ? Math.round((correctCount / questions.length) * 100) : 0;
        stats.innerText = `Score: ${correctCount} / ${questions.length} (${answeredCount} answered · ${pct}%)`;
        barFill.style.width = `${questions.length > 0 ? (answeredCount / questions.length) * 100 : 0}%`;
    }

    questions.forEach((q, idx) => {
        const qWrap = document.createElement("div");
        qWrap.className = "quiz-q";

        const qTitle = document.createElement("div");
        qTitle.className = "quiz-q-title";
        qTitle.innerText = `Q${idx + 1}. ${q.question}`;
        qWrap.appendChild(qTitle);

        const optGrid = document.createElement("div");
        optGrid.className = "quiz-options";

        const expBox = document.createElement("div");
        expBox.className = "quiz-explanation";
        expBox.innerText = `Correct Answer: ${q.correct_answer} — ${q.explanation || ""}`;

        const options = q.options || {};
        ["A", "B", "C", "D"].forEach(key => {
            if (!(key in options)) return;
            const optBtn = document.createElement("button");
            optBtn.className = "quiz-opt-btn";
            optBtn.innerText = `${key}. ${options[key]}`;
            optBtn.onclick = () => {
                optGrid.querySelectorAll(".quiz-opt-btn").forEach(b => b.classList.remove("correct", "wrong"));
                const isRight = key === q.correct_answer;
                optBtn.classList.add(isRight ? "correct" : "wrong");
                userAnswers[idx] = isRight;
                expBox.style.display = "block";
                refreshScore();
            };
            optGrid.appendChild(optBtn);
        });

        qWrap.appendChild(optGrid);
        qWrap.appendChild(expBox);
        card.appendChild(qWrap);
    });

    out.appendChild(card);
}

async function runQuiz() {
    const filename = document.getElementById("quizDocSelect").value;
    const numQuestions = parseInt(document.getElementById("quizCount").value, 10) || 20;
    const difficulty = document.getElementById("quizDifficulty").value || "medium";
    const status = document.getElementById("quizStatus");
    const out = document.getElementById("quizResult");
    const btn = document.getElementById("btnQuiz");

    if (!filename) {
        status.innerText = "Please upload and select a document first.";
        status.style.color = "#f87171";
        return;
    }

    btn.disabled = true;
    setLoadingStatus(status, `Generating ${numQuestions} ${difficulty} MCQs for ${filename}...`);
    out.innerHTML = "";

    try {
        const resp = await fetch("/tools/quiz", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ filename, num_questions: numQuestions, difficulty }),
        });
        const res = await resp.json();
        if (!resp.ok) throw new Error(res.detail || "Failed to generate quiz.");

        renderQuizArena(res);
        const count = (res.data && res.data.questions ? res.data.questions.length : numQuestions);
        status.innerText = `Quiz ready (${count} questions)! (${res.model_used || "AI"})`;
        status.style.color = "#4ade80";
    } catch (err) {
        status.innerText = `Error: ${err.message}`;
        status.style.color = "#f87171";
    } finally {
        btn.disabled = false;
    }
}

function askQuickPrompt(text) {
    const input = document.getElementById("chatInput");
    input.value = text;
    sendChatMessage();
}

function formatNowTime() {
    return new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
}

function animateThreadText(el, fullText, chatBox, onDone) {
    let idx = 0;
    const step = Math.max(12, Math.ceil(fullText.length / 18));
    const timer = setInterval(() => {
        idx = Math.min(fullText.length, idx + step);
        el.textContent = fullText.slice(0, idx);
        if (idx >= fullText.length) {
            clearInterval(timer);
            requestAnimationFrame(() => {
                chatBox.scrollTop = chatBox.scrollHeight;
            });
            if (onDone) onDone();
        }
    }, 35);
}

async function sendChatMessage() {
    const input = document.getElementById("chatInput");
    const text = input.value.trim();
    const chatBox = document.getElementById("chatBox");
    const sendBtn = document.getElementById("btnSendChat");

    if (text === "") return;

    // Create a threaded conversation card for this turn
    const thread = document.createElement("div");
    thread.className = "chat-thread has-reply";

    const userRow = document.createElement("div");
    userRow.className = "thread-item user";
    const userAv = document.createElement("div");
    userAv.className = "thread-avatar user-av";
    userAv.innerText = "You";
    const userBody = document.createElement("div");
    userBody.className = "thread-body";
    const userMeta = document.createElement("div");
    userMeta.className = "thread-meta";
    userMeta.innerHTML = `<span>Student</span><span>${formatNowTime()}</span>`;
    const userMsg = document.createElement("div");
    userMsg.className = "chat-message user";
    userMsg.innerText = text;
    userBody.appendChild(userMeta);
    userBody.appendChild(userMsg);
    userRow.appendChild(userAv);
    userRow.appendChild(userBody);

    const aiRow = document.createElement("div");
    aiRow.className = "thread-item ai";
    const aiAv = document.createElement("div");
    aiAv.className = "thread-avatar ai-av";
    aiAv.innerText = "AI";
    const aiBody = document.createElement("div");
    aiBody.className = "thread-body";
    const aiMeta = document.createElement("div");
    aiMeta.className = "thread-meta";
    const aiName = document.createElement("span");
    aiName.innerText = "DocMind AI";
    const threadTag = document.createElement("span");
    threadTag.className = "thread-badge";
    threadTag.innerText = "Processing...";
    aiMeta.appendChild(aiName);
    aiMeta.appendChild(threadTag);

    const aiMsg = document.createElement("div");
    aiMsg.className = "chat-message ai";
    aiMsg.innerHTML = `<span class="inline-spinner"></span> Routing query...`;

    aiBody.appendChild(aiMeta);
    aiBody.appendChild(aiMsg);
    aiRow.appendChild(aiAv);
    aiRow.appendChild(aiBody);

    thread.appendChild(userRow);
    thread.appendChild(aiRow);
    chatBox.appendChild(thread);

    input.value = "";
    sendBtn.disabled = true;
    chatBox.scrollTop = chatBox.scrollHeight;

    try {
        const response = await fetch("/search", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                query: text,
                selected_file: selectedFilename || null,
            }),
        });

        const data = await response.json();

        if (data.download_url) {
            threadTag.innerText = "Document Tool";
        } else if (data.evaluation && data.evaluation.used_web_scraping) {
            threadTag.innerText = "Web Fallback";
        } else if (data.evaluation && Array.isArray(data.evaluation.trace)) {
            threadTag.innerText = `${data.evaluation.trace.length} steps`;
        } else {
            threadTag.innerText = formatNowTime();
        }

        let replyText = data.answer || data.detail || "No response received.";
        if (Array.isArray(data.citations) && data.citations.length > 0) {
            const citeList = data.citations
                .map(c =>
                    c.page === "Web"
                        ? `${c.source} (Web)`
                        : c.page === "Full Document"
                        ? `${c.source} (Full Document)`
                        : `${c.source} (Page ${c.page})`
                )
                .join(", ");
            replyText += `\n\nVerified Sources: ${citeList}`;
        }

        aiMsg.innerHTML = "";
        const textNode = document.createElement("div");
        aiMsg.appendChild(textNode);

        animateThreadText(textNode, replyText, chatBox, () => {
            if (data.download_url && data.download_filename) {
                const dlWrap = document.createElement("div");
                dlWrap.className = "chat-download-wrap";
                const dlBtn = document.createElement("a");
                dlBtn.href = data.download_url;
                dlBtn.download = data.download_filename;
                dlBtn.className = "primary-btn download-btn";
                dlBtn.innerText = `Download PDF (${data.download_filename})`;
                dlWrap.appendChild(dlBtn);
                aiMsg.appendChild(dlWrap);
                chatBox.scrollTop = chatBox.scrollHeight;
            }
        });
    } catch (error) {
        threadTag.innerText = "Error";
        aiMsg.innerText = "Server error while processing your request.";
    } finally {
        sendBtn.disabled = false;
    }
}

document.getElementById("chatInput").addEventListener("keypress", function (e) {
    if (e.key === "Enter") {
        sendChatMessage();
    }
});

if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", loadDocuments);
} else {
    loadDocuments();
}
