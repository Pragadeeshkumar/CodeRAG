// ==========================================================================
// CodeRAG Studio Client JavaScript - app.js
// Vanilla ES6 Script managing layouts, tabs, API requests, and CDN renderers.
// ==========================================================================

document.addEventListener("DOMContentLoaded", () => {
    // Initialize Mermaid
    if (window.mermaid) {
        window.mermaid.initialize({
            startOnLoad: false,
            theme: 'dark',
            securityLevel: 'loose',
            themeVariables: {
                background: '#120e2e',
                primaryColor: '#8b5cf6',
                primaryTextColor: '#f1f5f9',
                lineColor: '#a78bfa',
                edgeLabelBackground: '#120e2e',
                nodeBorder: '#8b5cf6'
            }
        });
    }

    // --------------------------------------------------
    // App State Management
    // --------------------------------------------------
    const state = {
        repoId: null,
        repoName: null,
        indexedFilesCount: 0,
        chunksCount: 0,
        activeIngestType: "git", // git, local, zip
        activeTab: "chat",
        activeDocContent: "",
        charts: {
            accuracy: null,
            latency: null
        }
    };

    // Custom Toast Notification Function
    const showNotification = (message, type = "info") => {
        const container = document.getElementById("toast-container");
        if (!container) return;
        
        const toast = document.createElement("div");
        toast.className = `toast toast-${type}`;
        
        let iconClass = "fa-info-circle";
        if (type === "success") iconClass = "fa-check-circle";
        if (type === "error") iconClass = "fa-triangle-exclamation";
        
        toast.innerHTML = `
            <i class="fa-solid ${iconClass} toast-icon"></i>
            <span class="toast-message">${message}</span>
        `;
        
        container.appendChild(toast);
        
        // Trigger reflow
        toast.offsetHeight;
        
        // Show
        toast.classList.add("show");
        
        // Auto remove
        setTimeout(() => {
            toast.classList.remove("show");
            toast.addEventListener("transitionend", () => {
                toast.remove();
            });
        }, 4500);
    };

    // DOM Elements
    const elements = {
        // Configurations
        llmProvider: document.getElementById("llm-provider"),
        llmModel: document.getElementById("llm-model"),
        llmApiKey: document.getElementById("llm-api-key"),
        llmBaseUrl: document.getElementById("llm-base-url"),
        geminiGroup: document.getElementById("gemini-api-key-group"),
        localGroup: document.getElementById("local-url-group"),
        embeddingModel: document.getElementById("embedding-model"),
        
        // Ingestion inputs
        ingestTabBtns: document.querySelectorAll(".ingest-tab-btn"),
        gitForm: document.getElementById("ingest-form-git"),
        localForm: document.getElementById("ingest-form-local"),
        zipForm: document.getElementById("ingest-form-zip"),
        gitUrlInput: document.getElementById("repo-git-url"),
        localPathInput: document.getElementById("repo-local-path"),
        zipFileInput: document.getElementById("repo-zip-file"),
        btnIndexRepo: document.getElementById("btn-index-repo"),
        
        // Loading Modal overlay
        loadingOverlay: document.getElementById("loading-overlay"),
        loaderMessage: document.getElementById("loader-message"),
        
        // Tab system
        tabBtns: document.querySelectorAll(".tab-btn"),
        tabPanes: document.querySelectorAll(".tab-pane"),
        
        // Chat elements
        chatWelcome: document.getElementById("chat-welcome"),
        statsBox: document.getElementById("indexed-stats-box"),
        statRepoName: document.getElementById("stat-repo-name"),
        statFilesCount: document.getElementById("stat-files-count"),
        statChunksCount: document.getElementById("stat-chunks-count"),
        activeChatBox: document.getElementById("active-chat-box"),
        chatLog: document.getElementById("chat-log"),
        chatInput: document.getElementById("chat-input"),
        btnSendMessage: document.getElementById("btn-send-message"),
        
        // Architecture elements
        btnGenerateArch: document.getElementById("btn-generate-arch"),
        archContainer: document.getElementById("arch-container"),
        archCategories: document.getElementById("arch-categories"),
        archSummaryHigh: document.getElementById("arch-summary-high"),
        archSummaryComp: document.getElementById("arch-summary-comp"),
        archSummaryArch: document.getElementById("arch-summary-arch"),
        
        // Documentation elements
        docType: document.getElementById("doc-type"),
        btnGenerateDoc: document.getElementById("btn-generate-doc"),
        docOutputContainer: document.getElementById("doc-output-container"),
        btnDownloadDoc: document.getElementById("btn-download-doc"),
        docRenderedBody: document.getElementById("doc-rendered-body"),
        
        // Evaluation elements
        btnRunEval: document.getElementById("btn-run-eval"),
        evalContainer: document.getElementById("eval-container"),
        evalTableBody: document.getElementById("eval-table-body"),
        
        // Inline Status widgets
        sidebarStatus: document.getElementById("sidebar-status"),
        sidebarRepoName: document.getElementById("sidebar-repo-name"),
        sidebarFilesCount: document.getElementById("sidebar-files-count"),
        sidebarChunksCount: document.getElementById("sidebar-chunks-count"),
        repoStatusHeader: document.getElementById("repo-status-header"),
        headerRepoName: document.getElementById("header-repo-name"),
        headerFilesCount: document.getElementById("header-files-count"),
        headerChunksCount: document.getElementById("header-chunks-count")
    };

    // API Server URL
    const API_BASE = window.location.origin; // serves from same port

    // --------------------------------------------------
    // Event Listeners: Sidebar & Layout Controls
    // --------------------------------------------------

    // Toggle LLM input groups based on provider choice
    elements.llmProvider.addEventListener("change", (e) => {
        if (e.target.value === "gemini") {
            elements.geminiGroup.classList.remove("hidden");
            elements.localGroup.classList.add("hidden");
            elements.llmModel.value = "gemini-2.5-flash-lite";
        } else {
            elements.geminiGroup.classList.add("hidden");
            elements.localGroup.classList.remove("hidden");
            elements.llmModel.value = "deepseek-r1:1.5b";
        }
    });

    // Ingestion method tabs toggle
    elements.ingestTabBtns.forEach(btn => {
        btn.addEventListener("click", () => {
            elements.ingestTabBtns.forEach(b => b.classList.remove("active"));
            btn.classList.add("active");
            
            const type = btn.getAttribute("data-type");
            state.activeIngestType = type;
            
            // Toggle forms
            elements.gitForm.classList.remove("active");
            elements.localForm.classList.remove("active");
            elements.zipForm.classList.remove("active");
            
            if (type === "git") elements.gitForm.classList.add("active");
            else if (type === "local") elements.localForm.classList.add("active");
            else if (type === "zip") elements.zipForm.classList.add("active");
        });
    });

    // Main workspace tabs toggle
    elements.tabBtns.forEach(btn => {
        btn.addEventListener("click", () => {
            if (!state.repoId) {
                showNotification("Please index a repository in the sidebar first.", "info");
                return;
            }
            
            elements.tabBtns.forEach(b => b.classList.remove("active"));
            btn.classList.add("active");
            
            const tabId = btn.getAttribute("data-tab");
            state.activeTab = tabId;
            
            elements.tabPanes.forEach(pane => pane.classList.remove("active"));
            document.getElementById(`tab-content-${tabId}`).classList.add("active");
        });
    });

    // Auto-growing chat textarea input height
    elements.chatInput.addEventListener("input", function() {
        this.style.height = "auto";
        this.style.height = (this.scrollHeight) + "px";
    });

    // --------------------------------------------------
    // API Call: Indexing a Repository
    // --------------------------------------------------
    elements.btnIndexRepo.addEventListener("click", async () => {
        const formData = new FormData();
        formData.append("embedding_model", elements.embeddingModel.value);
        
        let valid = false;
        
        if (state.activeIngestType === "git") {
            const url = elements.gitUrlInput.value.trim();
            if (!url) {
                showNotification("Please enter a GitHub repository URL.", "error");
                return;
            }
            formData.append("github_url", url);
            valid = true;
            showLoader("Cloning GitHub repository and analyzing code structures...");
        } 
        else if (state.activeIngestType === "local") {
            const path = elements.localPathInput.value.trim();
            if (!path) {
                showNotification("Please enter a local folder path.", "error");
                return;
            }
            formData.append("local_path", path);
            valid = true;
            showLoader("Scanning directories and parsing workspace source files...");
        } 
        else if (state.activeIngestType === "zip") {
            const file = elements.zipFileInput.files[0];
            if (!file) {
                showNotification("Please select a ZIP file upload.", "error");
                return;
            }
            formData.append("zip_file", file);
            valid = true;
            showLoader("Extracting ZIP contents and parsing workspace structure...");
        }

        if (!valid) return;

        try {
            const response = await fetch(`${API_BASE}/upload`, {
                method: "POST",
                body: formData
            });

            if (!response.ok) {
                const err = await response.json();
                throw new Error(err.detail || "Ingestion parsing failed.");
            }

            const data = await response.json();
            
            // Update state
            state.repoId = data.repo_id;
            state.repoName = data.repo_name;
            state.indexedFilesCount = data.files_indexed;
            state.chunksCount = data.chunks_created;
            
            // Update UI elements
            elements.statRepoName.textContent = data.repo_name;
            elements.statFilesCount.textContent = data.files_indexed;
            elements.statChunksCount.textContent = data.chunks_created;
            
            // Populate and show new inline status elements
            elements.sidebarRepoName.textContent = data.repo_name;
            elements.sidebarFilesCount.textContent = data.files_indexed;
            elements.sidebarChunksCount.textContent = data.chunks_created;
            elements.sidebarStatus.classList.remove("hidden");
            
            elements.headerRepoName.textContent = data.repo_name;
            elements.headerFilesCount.textContent = data.files_indexed;
            elements.headerChunksCount.textContent = data.chunks_created;
            elements.repoStatusHeader.classList.remove("hidden");
            
            elements.chatWelcome.classList.remove("workspace-welcome-card");
            elements.chatWelcome.classList.add("hidden");
            elements.statsBox.classList.remove("hidden");
            elements.activeChatBox.classList.remove("hidden");
            
            // Clean active chat history on new load
            elements.chatLog.innerHTML = "";
            
            // Reset summaries/data
            elements.archContainer.classList.add("hidden");
            elements.docOutputContainer.classList.add("hidden");
            elements.evalContainer.classList.add("hidden");
        } catch (error) {
            showNotification(`Ingestion failed: ${error.message}`, "error");
        } finally {
            hideLoader();
        }
    });

    // --------------------------------------------------
    // API Call: Chat Interface
    // --------------------------------------------------
    const sendMessage = async () => {
        const text = elements.chatInput.value.trim();
        if (!text || !state.repoId) return;
        
        // Append user message
        appendMessage("user", text);
        elements.chatInput.value = "";
        elements.chatInput.style.height = "auto";
        
        // Show thinking block
        const botMessageElement = appendMessage("assistant", "<i class='fa-solid fa-ellipsis-stroke fa-beat-fade'></i> Analysing code context...");
        
        const payload = {
            repo_id: state.repoId,
            query: text,
            embedding_model: elements.embeddingModel.value,
            provider: elements.llmProvider.value,
            model_name: elements.llmModel.value,
            api_key: elements.llmApiKey.value || null,
            base_url: elements.llmBaseUrl.value || null
        };
        
        try {
            const response = await fetch(`${API_BASE}/chat`, {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify(payload)
            });
            
            if (!response.ok) {
                const err = await response.json();
                throw new Error(err.detail || "Chat generation error.");
            }
            
            const data = await response.json();
            
            // Render Marked Markdown response
            botMessageElement.innerHTML = marked.parse(data.answer);
            
            // Append references if returned
            if (data.references && data.references.length > 0) {
                const refBox = document.createElement("div");
                refBox.className = "references-box";
                refBox.innerHTML = `<div class="references-header"><i class="fa-solid fa-code"></i> Source References</div>`;
                
                data.references.forEach(ref => {
                    const card = document.createElement("div");
                    card.className = "ref-card";
                    card.innerHTML = `
                        <div class="ref-meta">
                            File: ${ref.file_path} | 
                            Symbol: ${ref.function_name || ref.class_name || 'global'} | 
                            Score: ${ref.re_rank_score.toFixed(4)}
                        </div>
                        <span class="ref-preview">${escapeHtml(ref.preview)}</span>
                    `;
                    refBox.appendChild(card);
                });
                botMessageElement.appendChild(refBox);
            }
            
        } catch (error) {
            botMessageElement.innerHTML = `<span style='color: #ef4444;'><i class='fa-solid fa-triangle-exclamation'></i> Error: ${error.message}</span>`;
        } finally {
            elements.chatLog.scrollTop = elements.chatLog.scrollHeight;
        }
    };

    elements.btnSendMessage.addEventListener("click", sendMessage);
    elements.chatInput.addEventListener("keydown", (e) => {
        if (e.key === "Enter" && !e.shiftKey) {
            e.preventDefault();
            sendMessage();
        }
    });

    // --------------------------------------------------
    // API Call: Architecture Breakdown Summary
    // --------------------------------------------------
    elements.btnGenerateArch.addEventListener("click", async () => {
        showLoader("Categorizing file paths and summarizing system flow...");
        
        const payload = {
            repo_id: state.repoId,
            provider: elements.llmProvider.value,
            model_name: elements.llmModel.value,
            api_key: elements.llmApiKey.value || null,
            base_url: elements.llmBaseUrl.value || null
        };
        
        try {
            const response = await fetch(`${API_BASE}/summary`, {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify(payload)
            });
            
            if (!response.ok) {
                const err = await response.json();
                throw new Error(err.detail || "Failed to summarize architecture.");
            }
            
            const data = await response.json();
            
            // Render Categories Grid
            elements.archCategories.innerHTML = "";
            Object.entries(data.categories).forEach(([cat, paths]) => {
                const card = document.createElement("div");
                card.className = "arch-cat-card";
                card.innerHTML = `
                    <h4>${cat}</h4>
                    <div class="count">${paths.length}</div>
                    <p style="font-size: 0.75rem; color: var(--text-dim);">files found</p>
                `;
                elements.archCategories.appendChild(card);
            });
            
            // Render text Markdown summaries
            elements.archSummaryHigh.innerHTML = marked.parse(data.high_level);
            elements.archSummaryComp.innerHTML = marked.parse(data.components);
            elements.archSummaryArch.innerHTML = marked.parse(data.architecture);
            
            // Render Mermaid architecture diagram
            if (data.diagram && window.mermaid) {
                const diagContainer = document.getElementById("diagram-container");
                diagContainer.innerHTML = `<pre class="mermaid">${data.diagram}</pre>`;
                try {
                    window.mermaid.run({
                        querySelector: '.mermaid'
                    });
                } catch (err) {
                    console.error("Mermaid rendering failed:", err);
                    diagContainer.innerHTML = `<p style="color: #ef4444; font-size: 0.9rem;">Failed to render architecture diagram.</p>`;
                }
            }
            
            elements.archContainer.classList.remove("hidden");
        } catch (error) {
            showNotification(`Summary generation failed: ${error.message}`, "error");
        } finally {
            hideLoader();
        }
    });

    // --------------------------------------------------
    // API Call: Documentation Generator
    // --------------------------------------------------
    elements.btnGenerateDoc.addEventListener("click", async () => {
        showLoader("Compiling documentation and code summaries...");
        
        const docVal = elements.docType.value;
        const payload = {
            repo_id: state.repoId,
            doc_type: docVal,
            provider: elements.llmProvider.value,
            model_name: elements.llmModel.value,
            api_key: elements.llmApiKey.value || null,
            base_url: elements.llmBaseUrl.value || null
        };
        
        try {
            const response = await fetch(`${API_BASE}/documentation`, {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify(payload)
            });
            
            if (!response.ok) throw new Error("Failed to generate documentation.");
            
            const data = await response.json();
            state.activeDocContent = data.documentation;
            
            // Render document markup
            elements.docRenderedBody.innerHTML = marked.parse(data.documentation);
            elements.docOutputContainer.classList.remove("hidden");
        } catch (error) {
            showNotification(`Documentation generation failed: ${error.message}`, "error");
        } finally {
            hideLoader();
        }
    });

    // Download document action
    elements.btnDownloadDoc.addEventListener("click", () => {
        if (!state.activeDocContent) return;
        const blob = new Blob([state.activeDocContent], { type: "text/markdown" });
        const url = URL.createObjectURL(blob);
        const a = document.createElement("a");
        a.href = url;
        a.download = `${elements.docType.value}_doc.md`;
        document.body.appendChild(a);
        a.click();
        document.body.removeChild(a);
        URL.revokeObjectURL(url);
    });

    // --------------------------------------------------
    // API Call: Model Benchmarking / Evaluation Suite
    // --------------------------------------------------
    elements.btnRunEval.addEventListener("click", async () => {
        showLoader("Running search accuracy tests across models. This will take a moment...");
        
        const payload = {
            repo_id: state.repoId,
            provider: elements.llmProvider.value,
            model_name: elements.llmModel.value,
            api_key: elements.llmApiKey.value || null,
            base_url: elements.llmBaseUrl.value || null
        };
        
        try {
            const response = await fetch(`${API_BASE}/evaluate`, {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify(payload)
            });
            
            if (!response.ok) {
                const err = await response.json();
                throw new Error(err.detail || "Failed to run evaluation benchmarking.");
            }
            
            const data = await response.json();
            const results = data.results;
            
            // Populate metric rows in table
            elements.evalTableBody.innerHTML = "";
            results.forEach(row => {
                const tr = document.createElement("tr");
                tr.innerHTML = `
                    <td style="font-weight: 600;">${row.model_name}</td>
                    <td>${(row.precision * 100).toFixed(1)}%</td>
                    <td>${(row.recall * 100).toFixed(1)}%</td>
                    <td>${row.avg_latency_ms.toFixed(1)} ms</td>
                `;
                elements.evalTableBody.appendChild(tr);
            });
            
            // Build accuracy chart (Precision vs Recall) using Chart.js
            renderAccuracyChart(results);
            
            // Build latency chart using Chart.js
            renderLatencyChart(results);
            
            elements.evalContainer.classList.remove("hidden");
        } catch (error) {
            showNotification(`Evaluation failed: ${error.message}`, "error");
        } finally {
            hideLoader();
        }
    });

    // Helper: Chart.js Accuracy Render
    function renderAccuracyChart(data) {
        if (state.charts.accuracy) {
            state.charts.accuracy.destroy();
        }
        
        const ctx = document.getElementById("chart-accuracy").getContext("2d");
        
        const labels = data.map(item => item.model_name);
        const precisions = data.map(item => item.precision);
        const recalls = data.map(item => item.recall);
        
        state.charts.accuracy = new Chart(ctx, {
            type: 'bar',
            data: {
                labels: labels,
                datasets: [
                    {
                        label: 'Precision',
                        data: precisions,
                        backgroundColor: '#c084fc', // light purple
                        borderWidth: 0,
                        borderRadius: 4
                    },
                    {
                        label: 'Recall',
                        data: recalls,
                        backgroundColor: '#3b82f6', // blue
                        borderWidth: 0,
                        borderRadius: 4
                    }
                ]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                scales: {
                    x: {
                        grid: { color: 'rgba(255, 255, 255, 0.05)' },
                        ticks: { color: '#94a3b8' }
                    },
                    y: {
                        min: 0,
                        max: 1.0,
                        grid: { color: 'rgba(255, 255, 255, 0.05)' },
                        ticks: { color: '#94a3b8' }
                    }
                },
                plugins: {
                    legend: {
                        labels: { color: '#f1f5f9' }
                    }
                }
            }
        });
    }

    // Helper: Chart.js Latency Render
    function renderLatencyChart(data) {
        if (state.charts.latency) {
            state.charts.latency.destroy();
        }
        
        const ctx = document.getElementById("chart-latency").getContext("2d");
        const labels = data.map(item => item.model_name);
        const latencies = data.map(item => item.avg_latency_ms);
        
        state.charts.latency = new Chart(ctx, {
            type: 'bar',
            data: {
                labels: labels,
                datasets: [
                    {
                        label: 'Latency (ms)',
                        data: latencies,
                        backgroundColor: '#f472b6', // pink
                        borderWidth: 0,
                        borderRadius: 4,
                        barPercentage: 0.5
                    }
                ]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                scales: {
                    x: {
                        grid: { color: 'rgba(255, 255, 255, 0.05)' },
                        ticks: { color: '#94a3b8' }
                    },
                    y: {
                        grid: { color: 'rgba(255, 255, 255, 0.05)' },
                        ticks: { color: '#94a3b8' }
                    }
                },
                plugins: {
                    legend: {
                        labels: { color: '#f1f5f9' }
                    }
                }
            }
        });
    }

    // --------------------------------------------------
    // Common Helper Utilities
    // --------------------------------------------------
    function showLoader(message) {
        elements.loaderMessage.textContent = message;
        elements.loadingOverlay.classList.remove("hidden");
    }

    function hideLoader() {
        elements.loadingOverlay.classList.add("hidden");
    }

    function appendMessage(sender, text) {
        const msg = document.createElement("div");
        msg.className = `message message-${sender}`;
        msg.innerHTML = text; // user text or initial bot loader is raw text/HTML
        elements.chatLog.appendChild(msg);
        elements.chatLog.scrollTop = elements.chatLog.scrollHeight;
        return msg;
    }

    function escapeHtml(text) {
        const map = {
            '&': '&amp;',
            '<': '&lt;',
            '>': '&gt;',
            '"': '&quot;',
            "'": '&#039;'
        };
        return text.replace(/[&<>"']/g, function(m) { return map[m]; });
    }
});
