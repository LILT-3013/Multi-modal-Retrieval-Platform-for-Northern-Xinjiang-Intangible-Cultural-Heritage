/**
 * 北疆非遗多模态检索平台 - 前端交互逻辑
 * 处理图片上传、拖拽、搜索表单提交、结果渲染、AI对话
 */

document.addEventListener('DOMContentLoaded', function () {

    // ==========================================
    // AI助手对话框
    // ==========================================
    initChatDialog();

    // ==========================================
    // 推荐搜索词（点击填入搜索框，不自动搜索）
    // ==========================================
    var suggestionTags = document.querySelectorAll('.suggestion-tag');
    var searchTextInput = document.getElementById('searchText');

    suggestionTags.forEach(function (tag) {
        tag.addEventListener('click', function () {
            var keyword = this.getAttribute('data-keyword');
            if (searchTextInput) {
                // 填入搜索框
                searchTextInput.value = keyword;
                // 聚焦到搜索框，方便用户修改或按回车搜索
                searchTextInput.focus();
                // 光标移到文字末尾
                searchTextInput.setSelectionRange(keyword.length, keyword.length);
            }
            // 高亮当前选中的标签
            suggestionTags.forEach(function (t) { t.classList.remove('active'); });
            this.classList.add('active');
            // 不自动搜索，用户需要手动点击"开始检索"
        });
    });

    // 手动输入时清除标签高亮
    if (searchTextInput) {
        searchTextInput.addEventListener('input', function () {
            suggestionTags.forEach(function (t) { t.classList.remove('active'); });
        });
    }

    // ==========================================
    // 图片上传与拖拽处理
    // ==========================================
    var uploadZone = document.getElementById('uploadZone');
    var uploadContent = document.getElementById('uploadContent');
    var uploadPreview = document.getElementById('uploadPreview');
    var previewImage = document.getElementById('previewImage');
    var imageInput = document.getElementById('imageInput');
    var removeImageBtn = document.getElementById('removeImage');

    if (uploadZone && imageInput) {
        // 点击上传区域触发文件选择
        uploadZone.addEventListener('click', function (e) {
            // 防止点击"移除"按钮时也触发文件选择
            if (e.target.closest('#removeImage')) return;
            imageInput.click();
        });

        // 文件选择变更时显示预览
        imageInput.addEventListener('change', function () {
            if (this.files && this.files[0]) {
                showImagePreview(this.files[0]);
            }
        });

        // 拖拽事件处理
        uploadZone.addEventListener('dragover', function (e) {
            e.preventDefault();
            e.stopPropagation();
            uploadZone.classList.add('drag-over');
        });

        uploadZone.addEventListener('dragleave', function (e) {
            e.preventDefault();
            e.stopPropagation();
            uploadZone.classList.remove('drag-over');
        });

        uploadZone.addEventListener('drop', function (e) {
            e.preventDefault();
            e.stopPropagation();
            uploadZone.classList.remove('drag-over');

            var files = e.dataTransfer.files;
            if (files && files[0]) {
                // 验证文件类型
                var validTypes = ['image/jpeg', 'image/png', 'image/webp'];
                if (validTypes.indexOf(files[0].type) === -1) {
                    showNotification('请上传 JPG、PNG 或 WEBP 格式的图片', 'warning');
                    return;
                }
                // 验证文件大小（10MB）
                if (files[0].size > 10 * 1024 * 1024) {
                    showNotification('图片大小不能超过 10MB', 'warning');
                    return;
                }
                // 将文件赋值给 input（用于表单提交）
                var dataTransfer = new DataTransfer();
                dataTransfer.items.add(files[0]);
                imageInput.files = dataTransfer.files;
                showImagePreview(files[0]);
            }
        });

        // 移除已选图片
        if (removeImageBtn) {
            removeImageBtn.addEventListener('click', function (e) {
                e.preventDefault();
                e.stopPropagation();
                imageInput.value = '';
                uploadContent.classList.remove('d-none');
                uploadPreview.classList.add('d-none');
                previewImage.src = '';
            });
        }
    }

    /**
     * 显示图片预览
     */
    function showImagePreview(file) {
        var reader = new FileReader();
        reader.onload = function (e) {
            previewImage.src = e.target.result;
            uploadContent.classList.add('d-none');
            uploadPreview.classList.remove('d-none');
        };
        reader.readAsDataURL(file);
    }

    // ==========================================
    // 搜索表单提交
    // ==========================================
    var searchForm = document.getElementById('searchForm');
    var searchBtn = document.getElementById('searchBtn');
    var loadingSection = document.getElementById('loadingSection');
    var resultsSection = document.getElementById('resultsSection');
    var resultsContainer = document.getElementById('resultsContainer');
    var resultsCount = document.getElementById('resultsCount');
    var noResults = document.getElementById('noResults');

    if (searchForm) {
        searchForm.addEventListener('submit', function (e) {
            e.preventDefault();

            var searchText = document.getElementById('searchText').value.trim();
            var imageFile = imageInput ? imageInput.files[0] : null;

            // 至少需要文本或图片之一
            if (!searchText && !imageFile) {
                showNotification('请输入搜索文本或上传图片', 'warning');
                return;
            }

            // 显示加载动画，隐藏结果
            if (loadingSection) loadingSection.classList.remove('d-none');
            if (resultsSection) resultsSection.classList.add('d-none');
            if (searchBtn) searchBtn.disabled = true;

            // 构建表单数据
            var formData = new FormData();
            if (searchText) formData.append('text', searchText);
            if (imageFile) formData.append('file', imageFile);

            // 发送搜索请求到 /api/search
            fetch('/api/search', {
                method: 'POST',
                body: formData
            })
            .then(function (response) {
                return response.json();
            })
            .then(function (data) {
                // 隐藏加载，显示结果
                if (loadingSection) loadingSection.classList.add('d-none');
                if (resultsSection) resultsSection.classList.remove('d-none');

                if (data.code === 200) {
                    renderResults(data.data || []);
                } else {
                    showNotification(data.message || '检索失败', 'error');
                    if (resultsSection) resultsSection.classList.add('d-none');
                }
            })
            .catch(function (err) {
                if (loadingSection) loadingSection.classList.add('d-none');
                showNotification('搜索失败，请稍后重试: ' + err.message, 'error');
            })
            .finally(function () {
                if (searchBtn) searchBtn.disabled = false;
            });
        });
    }

    /**
     * 渲染搜索结果
     */
    function renderResults(results) {
        if (!resultsContainer) return;

        // 清空容器
        resultsContainer.innerHTML = '';

        if (results.length === 0) {
            if (noResults) noResults.classList.remove('d-none');
            if (resultsCount) resultsCount.textContent = '共找到 0 条结果';
            return;
        }

        if (noResults) noResults.classList.add('d-none');
        if (resultsCount) resultsCount.textContent = '共找到 ' + results.length + ' 条结果';

        results.forEach(function (item) {
            var scorePercent = (item.score * 100).toFixed(1);
            var scoreWidth = Math.max(Math.round(item.score * 100), 2);

            var col = document.createElement('div');
            col.className = 'col-md-6 col-lg-4 mb-4';

            col.innerHTML =
                '<div class="result-card">' +
                '    <div class="result-card-image">' +
                '        <img src="/images/' + encodeURIComponent(item.image_filename || '') + '" alt="' + escapeHtml(item.name) + '" onerror="this.style.display=\'none\';this.nextElementSibling.style.display=\'flex\';">' +
                '        <div class="result-card-image-placeholder" style="display:none;">' +
                '            <i class="bi bi-image"></i>' +
                '        </div>' +
                '    </div>' +
                '    <div class="result-card-header">' +
                '        <h5 class="result-name">' + escapeHtml(item.name) + '</h5>' +
                '        <span class="badge category-badge">' + escapeHtml(item.category) + '</span>' +
                '    </div>' +
                '    <div class="similarity-bar mb-3">' +
                '        <div class="d-flex justify-content-between align-items-center mb-1">' +
                '            <span class="similarity-label">综合匹配度</span>' +
                '            <span class="similarity-value">' + scorePercent + '%</span>' +
                '        </div>' +
                '        <div class="progress">' +
                '            <div class="progress-bar similarity-progress"' +
                '                 role="progressbar"' +
                '                 style="width: ' + scoreWidth + '%"' +
                '                 aria-valuenow="' + scoreWidth + '"' +
                '                 aria-valuemin="0" aria-valuemax="100">' +
                '            </div>' +
                '        </div>' +
                '    </div>' +
                '    <div class="result-info">' +
                '        <p><i class="bi bi-tools me-1"></i><strong>工艺：</strong>' + escapeHtml(item.craft || '暂无') + '</p>' +
                '        <p><i class="bi bi-geo-alt me-1"></i><strong>地区：</strong>' + escapeHtml(item.region || '暂无') + '</p>' +
                '        <p><i class="bi bi-person me-1"></i><strong>传承人：</strong>' + escapeHtml(item.inheritor || '暂无') + '</p>' +
                '    </div>' +
                '    <a href="/detail/' + item.id + '" class="btn btn-detail">' +
                '        <i class="bi bi-eye me-1"></i>查看详情' +
                '    </a>' +
                '</div>';

            resultsContainer.appendChild(col);
        });
    }

    // ==========================================
    // 通知提示（替代 alert）
    // ==========================================

    /**
     * 显示页面通知
     * type: 'success' | 'warning' | 'error' | 'info'
     */
    function showNotification(message, type) {
        type = type || 'info';

        var iconMap = {
            success: 'bi-check-circle-fill',
            warning: 'bi-exclamation-triangle-fill',
            error: 'bi-x-circle-fill',
            info: 'bi-info-circle-fill'
        };

        var bgMap = {
            success: '#27AE60',
            warning: '#F39C12',
            error: '#C0392B',
            info: '#8B0000'
        };

        var toast = document.createElement('div');
        toast.className = 'custom-notification';
        toast.style.cssText =
            'position: fixed; top: 80px; right: 20px; z-index: 9999;' +
            'background: ' + bgMap[type] + '; color: #fff;' +
            'padding: 12px 20px; border-radius: 8px;' +
            'box-shadow: 0 4px 15px rgba(0,0,0,0.2);' +
            'display: flex; align-items: center; gap: 8px;' +
            'font-size: 14px; max-width: 400px;' +
            'animation: slideIn 0.3s ease;';

        toast.innerHTML =
            '<i class="bi ' + iconMap[type] + '"></i>' +
            '<span>' + escapeHtml(message) + '</span>';

        document.body.appendChild(toast);

        // 3秒后自动移除
        setTimeout(function () {
            toast.style.opacity = '0';
            toast.style.transform = 'translateX(100px)';
            toast.style.transition = 'all 0.3s ease';
            setTimeout(function () {
                if (toast.parentNode) {
                    toast.parentNode.removeChild(toast);
                }
            }, 300);
        }, 3000);
    }

    // ==========================================
    // 工具函数
    // ==========================================

    /**
     * HTML 转义，防止 XSS
     */
    function escapeHtml(text) {
        if (!text) return '';
        var div = document.createElement('div');
        div.appendChild(document.createTextNode(text));
        return div.innerHTML;
    }

    // 注入滑入动画样式
    var styleEl = document.createElement('style');
    styleEl.textContent =
        '@keyframes slideIn { from { opacity: 0; transform: translateX(100px); } to { opacity: 1; transform: translateX(0); } }';
    document.head.appendChild(styleEl);

    // ==========================================
    // AI助手对话框功能
    // ==========================================
    function initChatDialog() {
        var chatToggleBtn = document.getElementById('chatToggleBtn');
        var chatDialog = document.getElementById('chatDialog');
        var closeChatBtn = document.getElementById('closeChatBtn');
        var chatInput = document.getElementById('chatInput');
        var sendChatBtn = document.getElementById('sendChatBtn');
        var chatMessages = document.getElementById('chatMessages');
        var chatImageInput = document.getElementById('chatImageInput');

        if (!chatToggleBtn || !chatDialog) return;

        chatToggleBtn.addEventListener('click', function () {
            chatDialog.classList.toggle('d-none');
            if (!chatDialog.classList.contains('d-none')) {
                chatInput.focus();
            }
        });

        closeChatBtn.addEventListener('click', function () {
            chatDialog.classList.add('d-none');
        });

        chatInput.addEventListener('keydown', function (e) {
            if (e.key === 'Enter' && !e.shiftKey) {
                e.preventDefault();
                sendChatMessage();
            }
        });

        sendChatBtn.addEventListener('click', sendChatMessage);

        chatImageInput.addEventListener('change', function () {
            if (this.files && this.files[0]) {
                var fileName = this.files[0].name;
                showNotification('图片已添加: ' + fileName, 'success');
            }
        });

        var suggestions = document.querySelectorAll('.chat-suggestions li');
        suggestions.forEach(function (li) {
            li.addEventListener('click', function () {
                chatInput.value = this.textContent;
                chatInput.focus();
            });
        });

        function sendChatMessage() {
            var text = chatInput.value.trim();
            var imageFile = chatImageInput ? chatImageInput.files[0] : null;

            if (!text && !imageFile) {
                showNotification('请输入问题或上传图片', 'warning');
                return;
            }

            appendMessage('user', text, imageFile);

            chatInput.value = '';
            if (chatImageInput) chatImageInput.value = '';
            sendChatBtn.disabled = true;

            appendTypingIndicator();

            var formData = new FormData();
            if (text) formData.append('text', text);
            if (imageFile) formData.append('file', imageFile);

            fetch('/api/chat', {
                method: 'POST',
                body: formData
            })
            .then(function (response) {
                return response.json();
            })
            .then(function (data) {
                removeTypingIndicator();

                if (data.code === 200) {
                    appendMessage('bot', data.data.answer, null, data.data.sources);
                } else {
                    appendMessage('bot', '[错误] ' + (data.message || '对话失败'));
                }
            })
            .catch(function (err) {
                removeTypingIndicator();
                appendMessage('bot', '[错误] 网络请求失败: ' + err.message);
            })
            .finally(function () {
                sendChatBtn.disabled = false;
            });
        }

        function appendMessage(role, content, imageFile, sources) {
            var messageDiv = document.createElement('div');
            messageDiv.className = 'chat-message chat-message-' + role;

            var avatar = document.createElement('div');
            avatar.className = 'chat-avatar';
            avatar.innerHTML = role === 'user' ? '<i class="bi bi-person"></i>' : '<i class="bi bi-robot"></i>';

            var contentDiv = document.createElement('div');
            contentDiv.className = 'chat-content';

            if (imageFile) {
                var reader = new FileReader();
                reader.onload = function (e) {
                    var img = document.createElement('img');
                    img.src = e.target.result;
                    img.style.maxWidth = '200px';
                    img.style.borderRadius = '8px';
                    img.style.marginBottom = '0.5rem';
                    contentDiv.insertBefore(img, contentDiv.firstChild);
                };
                reader.readAsDataURL(imageFile);
            }

            var paragraphs = content.split('\n');
            paragraphs.forEach(function (p) {
                if (p.trim()) {
                    var pEl = document.createElement('p');
                    pEl.textContent = p.trim();
                    contentDiv.appendChild(pEl);
                }
            });

            if (sources && sources.length > 0) {
                var sourcesDiv = document.createElement('div');
                sourcesDiv.className = 'chat-sources';
                sourcesDiv.innerHTML = '<div class="chat-sources-title">参考资料</div>';

                sources.slice(0, 3).forEach(function (src) {
                    var item = document.createElement('div');
                    item.className = 'chat-source-item';
                    item.innerHTML =
                        '<a href="/detail/' + src.id + '">' + escapeHtml(src.name) + '</a>' +
                        '<div class="chat-source-meta">' + escapeHtml(src.category) + ' · ' + escapeHtml(src.region) + '</div>';
                    sourcesDiv.appendChild(item);
                });

                contentDiv.appendChild(sourcesDiv);
            }

            messageDiv.appendChild(avatar);
            messageDiv.appendChild(contentDiv);
            chatMessages.appendChild(messageDiv);

            chatMessages.scrollTop = chatMessages.scrollHeight;
        }

        function appendTypingIndicator() {
            var typingDiv = document.createElement('div');
            typingDiv.id = 'chatTyping';
            typingDiv.className = 'chat-message chat-message-bot';
            typingDiv.innerHTML =
                '<div class="chat-avatar"><i class="bi bi-robot"></i></div>' +
                '<div class="chat-content">' +
                '<div class="chat-typing-indicator">' +
                '<div class="chat-typing-dot"></div>' +
                '<div class="chat-typing-dot"></div>' +
                '<div class="chat-typing-dot"></div>' +
                '</div>' +
                '</div>';
            chatMessages.appendChild(typingDiv);
            chatMessages.scrollTop = chatMessages.scrollHeight;
        }

        function removeTypingIndicator() {
            var typingDiv = document.getElementById('chatTyping');
            if (typingDiv) {
                typingDiv.remove();
            }
        }
    }

});
