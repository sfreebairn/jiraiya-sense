"use strict";

(() => {
  const elements = {
    storyList: document.getElementById("story-list"),
    playerProfileButton: document.getElementById("player-profile-button"),
    playerProfilePanel: document.getElementById("player-profile-panel"),
    playerProfilePortrait: document.getElementById("player-profile-portrait"),
    playerGeneratePortraitButton: document.getElementById("player-generate-portrait-button"),
    playerUploadPortraitButton: document.getElementById("player-upload-portrait-button"),
    playerPortraitFileInput: document.getElementById("player-portrait-file-input"),
    playerRemovePortraitButton: document.getElementById("player-remove-portrait-button"),
    playerProfileForm: document.getElementById("player-profile-form"),
    playerNameInput: document.getElementById("player-name-input"),
    playerRoleInput: document.getElementById("player-role-input"),
    playerAppearanceInput: document.getElementById("player-appearance-input"),
    playerNotesInput: document.getElementById("player-notes-input"),
    playerPreferencesInput: document.getElementById("player-preferences-input"),
    playerProfileStatus: document.getElementById("player-profile-status"),
    closePlayerProfileButton: document.getElementById("close-player-profile-button"),
    imageLabButton: document.getElementById("image-lab-button"),
    imageLabPanel: document.getElementById("image-lab-panel"),
    imageLabCloseButton: document.getElementById("image-lab-close-button"),
    imageLabEngineSelect: document.getElementById("image-lab-engine-select"),
    imageLabPrompt: document.getElementById("image-lab-prompt"),
    imageLabNegativePrompt: document.getElementById("image-lab-negative-prompt"),
    imageLabWidth: document.getElementById("image-lab-width"),
    imageLabHeight: document.getElementById("image-lab-height"),
    imageLabSteps: document.getElementById("image-lab-steps"),
    imageLabCfg: document.getElementById("image-lab-cfg"),
    imageLabSampler: document.getElementById("image-lab-sampler"),
    imageLabScheduler: document.getElementById("image-lab-scheduler"),
    imageLabSeed: document.getElementById("image-lab-seed"),
    imageLabRandomSeed: document.getElementById("image-lab-random-seed"),
    imageLabReferences: document.getElementById("image-lab-references"),
    imageLabReferenceInput: document.getElementById("image-lab-reference-input"),
    imageLabReferenceList: document.getElementById("image-lab-reference-list"),
    imageLabReferenceWeight: document.getElementById("image-lab-reference-weight"),
    imageLabGenerateButton: document.getElementById("image-lab-generate-button"),
    imageLabProgress: document.getElementById("image-lab-progress"),
    imageLabStatus: document.getElementById("image-lab-status"),
    imageLabResult: document.getElementById("image-lab-result"),
    imageLabResultImage: document.getElementById("image-lab-result-image"),
    imageLabResultSettings: document.getElementById("image-lab-result-settings"),
    imageLabHistory: document.getElementById("image-lab-history"),
    newStoryButton: document.getElementById("new-story-button"),
    newStoryForm: document.getElementById("new-story-form"),
    titleInput: document.getElementById("story-title-input"),
    setupInput: document.getElementById("setup-prompt-input"),
    structureSelect: document.getElementById("story-structure-select"),
    styleSelect: document.getElementById("visual-style-select"),
    artEngineSelect: document.getElementById("art-engine-select"),
    surpriseConceptInput: document.getElementById("surprise-concept-input"),
    surpriseConceptButton: document.getElementById("surprise-concept-button"),
    modelSelect: document.getElementById("model-select"),
    modelSelectorGroup: document.getElementById("model-selector-group"),
    initialCharactersSection: document.getElementById("initial-characters-section"),
    initialCharactersList: document.getElementById("initial-characters-list"),
    addInitialCharacterButton: document.getElementById("add-initial-character-button"),
    cancelNewStoryButton: document.getElementById("cancel-new-story-button"),
    deleteStoryButton: document.getElementById("delete-story-button"),
    emptyState: document.getElementById("empty-state"),
    chatView: document.getElementById("chat-view"),
    chatHeading: document.querySelector(".chat-heading"),
    appShell: document.querySelector(".app-shell"),
    activeStoryTitle: document.getElementById("active-story-title"),
    storyDetailsButton: document.getElementById("story-details-button"),
    storyDetailsPanel: document.getElementById("story-details-panel"),
    tabStoryBible: document.getElementById("tab-story-bible"),
    tabMemoryCast: document.getElementById("tab-memory-cast"),
    storyBibleSection: document.getElementById("story-bible-section"),
    memoryCastSection: document.getElementById("memory-cast-section"),
    storyBibleModeBadge: document.getElementById("story-bible-mode-badge"),
    storyBibleActList: document.getElementById("story-bible-act-list"),
    storyBibleForm: document.getElementById("story-bible-form"),
    storyBibleStructure: document.getElementById("story-bible-structure"),
    storyBibleActInputs: document.getElementById("story-bible-act-inputs"),
    storyBibleRulesList: document.getElementById("story-bible-rules-list"),
    addWorldRuleButton: document.getElementById("add-world-rule-button"),
    saveStoryBibleButton: document.getElementById("save-story-bible-button"),
    generateStoryBibleButton: document.getElementById("generate-story-bible-button"),
    storyBibleStatus: document.getElementById("story-bible-status"),
    storyMemoryForm: document.getElementById("story-memory-form"),
    editSetupPrompt: document.getElementById("edit-setup-prompt"),
    editStoryMemory: document.getElementById("edit-story-memory"),
    editVisualStyle: document.getElementById("edit-visual-style"),
    editArtEngine: document.getElementById("edit-art-engine"),
    editModelSelect: document.getElementById("edit-model-select"),
    storyMemoryStatus: document.getElementById("story-memory-status"),
    autoMemoryButton: document.getElementById("auto-memory-button"),
    characterList: document.getElementById("character-list"),
    characterForm: document.getElementById("character-form"),
    characterNameInput: document.getElementById("character-name-input"),
    characterDescriptionInput: document.getElementById("character-description-input"),
    characterAppearanceInput: document.getElementById("character-appearance-input"),
    saveCharacterButton: document.getElementById("save-character-button"),
    cancelCharacterButton: document.getElementById("cancel-character-button"),
    transcript: document.getElementById("chat-transcript"),
    composerForm: document.getElementById("composer-form"),
    messageInput: document.getElementById("message-input"),
    replyLengthSelect: document.getElementById("reply-length-select"),
    sendButton: document.getElementById("send-button"),
    errorBanner: document.getElementById("error-banner"),
    statusDot: document.getElementById("status-dot"),
    statusText: document.getElementById("status-text"),
    imageLightbox: document.getElementById("image-lightbox"),
    lightboxImage: document.getElementById("lightbox-image"),
    lightboxCloseButton: document.getElementById("lightbox-close-button"),
  };

  const state = {
    stories: [],
    story: null,
    messages: [],
    characters: [],
    editingCharacterId: null,
    editingMessageId: null,
    sending: false,
    generatingImage: false,
    imagePrompts: {},
    imageReferences: {},
    preferredModel: "",
    installedModels: [],
    serverArtEngine: "sdxl",
    playerProfile: null,
    imageLabEngines: [],
    imageLabReferences: [],
    generatingImageLab: false,
  };

  let lastTranscriptScrollTop = 0;
  let lastTranscriptClientHeight = 0;
  let headingToggleLockUntil = 0;
  let formSessionDefaultStyle = elements.styleSelect.value;

  function showError(message) {
    elements.errorBanner.textContent = message;
    elements.errorBanner.hidden = false;
  }

  function clearError() {
    elements.errorBanner.textContent = "";
    elements.errorBanner.hidden = true;
  }

  async function request(url, options) {
    let response;
    try {
      response = await fetch(url, options);
    } catch (error) {
      showError("Unable to reach the server. Check your connection and try again.");
      throw error;
    }

    let data = {};
    try {
      data = await response.json();
    } catch (error) {
      data = {};
    }
    if (!response.ok) {
      const detail = typeof data.detail === "string" ? data.detail : "Request failed.";
      showError(detail);
      const error = new Error(detail);
      error.status = response.status;
      throw error;
    }
    clearError();
    return data;
  }

  function imageLabEngine() {
    return state.imageLabEngines.find(
      (engine) => engine.id === elements.imageLabEngineSelect.value,
    );
  }

  function applyImageLabEngineDefaults() {
    const engine = imageLabEngine();
    if (!engine) {
      return;
    }
    const defaults = engine.defaults;
    elements.imageLabWidth.value = defaults.width;
    elements.imageLabHeight.value = defaults.height;
    elements.imageLabSteps.value = defaults.steps;
    elements.imageLabCfg.value = defaults.cfg;
    elements.imageLabSampler.value = defaults.sampler;
    elements.imageLabScheduler.value = defaults.scheduler;
    elements.imageLabNegativePrompt.value = defaults.negative_prompt || "";
    const cfgLabel = elements.imageLabPanel.querySelector(
      'label[for="image-lab-cfg"]',
    );
    if (cfgLabel) {
      cfgLabel.textContent = engine.id === "flux" ? "Guidance" : "CFG";
    }
    const canReference = Boolean(engine.supports_references);
    elements.imageLabReferences.hidden = !canReference;
    elements.imageLabReferenceInput.disabled = !canReference;
    elements.imageLabReferenceWeight.disabled = !canReference;
  }

  async function loadImageLabEngines() {
    const data = await request("/api/image-lab/engines");
    state.imageLabEngines = Array.isArray(data.engines) ? data.engines : [];
    elements.imageLabEngineSelect.replaceChildren();
    for (const engine of state.imageLabEngines) {
      const option = document.createElement("option");
      option.value = engine.id;
      option.textContent = engine.available
        ? engine.label
        : `${engine.label} (unavailable)`;
      option.disabled = !engine.available;
      elements.imageLabEngineSelect.append(option);
    }
    const preferred = state.imageLabEngines.some(
      (engine) => engine.id === data.default_engine,
    )
      ? data.default_engine
      : state.imageLabEngines[0]?.id;
    if (preferred) {
      elements.imageLabEngineSelect.value = preferred;
      applyImageLabEngineDefaults();
    }
  }

  function renderImageLabReferences() {
    elements.imageLabReferenceList.replaceChildren();
    for (const reference of state.imageLabReferences) {
      const row = document.createElement("div");
      row.className = "image-lab-reference-item";
      const image = document.createElement("img");
      image.src = reference.url;
      image.alt = "Reference image";
      const name = document.createElement("span");
      name.textContent = reference.filename;
      const remove = document.createElement("button");
      remove.type = "button";
      remove.className = "button button-secondary";
      remove.textContent = "Remove";
      remove.addEventListener("click", () => {
        state.imageLabReferences = state.imageLabReferences.filter(
          (item) => item.filename !== reference.filename,
        );
        renderImageLabReferences();
      });
      row.append(image, name, remove);
      elements.imageLabReferenceList.append(row);
    }
  }

  async function uploadImageLabReferences(files) {
    const selectedFiles = Array.from(
      files || elements.imageLabReferenceInput.files || [],
    );
    if (
      state.imageLabReferences.length + selectedFiles.length >
      (imageLabEngine()?.max_references || 0)
    ) {
      elements.imageLabStatus.textContent = "You can use up to 4 reference images.";
      elements.imageLabReferenceInput.value = "";
      return;
    }
    elements.imageLabStatus.textContent = "";
    try {
      for (const file of selectedFiles) {
        const uploaded = await request("/api/image-lab/references", {
          method: "POST",
          headers: { "Content-Type": file.type || "application/octet-stream" },
          body: file,
        });
        state.imageLabReferences.push(uploaded);
      }
      renderImageLabReferences();
    } catch (error) {
      elements.imageLabStatus.textContent = error.message || "Reference upload failed.";
    } finally {
      elements.imageLabReferenceInput.value = "";
    }
  }

  async function loadImageLabHistory() {
    const data = await request("/api/image-lab/history");
    elements.imageLabHistory.replaceChildren();
    for (const run of data.runs || []) {
      const item = document.createElement("li");
      item.className = "image-lab-history-item";
      const image = document.createElement("img");
      image.src = run.url;
      image.alt = `${run.engine} run`;
      const details = document.createElement("div");
      const prompt = document.createElement("p");
      prompt.textContent = `${run.engine}: ${run.prompt.slice(0, 100)}`;
      const seed = document.createElement("p");
      seed.textContent = `Seed ${run.seed}`;
      const select = document.createElement("button");
      select.type = "button";
      select.className = "button button-secondary";
      select.textContent = "Load";
      select.addEventListener("click", () => applyImageLabHistoryRun(run));
      const reuse = document.createElement("button");
      reuse.type = "button";
      reuse.className = "button button-secondary";
      reuse.textContent = "Reuse seed";
      reuse.addEventListener("click", () => reuseImageLabSeed(run.seed));
      const remove = document.createElement("button");
      remove.type = "button";
      remove.className = "button button-danger";
      remove.textContent = "Delete";
      remove.addEventListener("click", async () => {
        try {
          await request(`/api/image-lab/history/${run.id}`, { method: "DELETE" });
          await loadImageLabHistory();
        } catch (error) {
          elements.imageLabStatus.textContent = error.message || "Could not delete run.";
        }
      });
      details.append(prompt, seed, select, reuse, remove);
      item.append(image, details);
      elements.imageLabHistory.append(item);
    }
  }

  function reuseImageLabSeed(seed) {
    elements.imageLabSeed.value = seed;
    elements.imageLabRandomSeed.checked = false;
  }

  function applyImageLabHistoryRun(run) {
    elements.imageLabEngineSelect.value = run.engine;
    applyImageLabEngineDefaults();
    elements.imageLabPrompt.value = run.prompt;
    elements.imageLabNegativePrompt.value = run.negative_prompt;
    elements.imageLabWidth.value = run.width;
    elements.imageLabHeight.value = run.height;
    elements.imageLabSteps.value = run.steps;
    elements.imageLabCfg.value = run.cfg;
    elements.imageLabSampler.value = run.sampler;
    elements.imageLabScheduler.value = run.scheduler;
    reuseImageLabSeed(run.seed);
    elements.imageLabReferenceWeight.value = run.reference_weight;
    state.imageLabReferences = (run.reference_images || []).map((filename) => ({
      filename,
      url: `/api/images/${filename}`,
    }));
    renderImageLabReferences();
  }

  function pollImageLabProgress() {
    let stopped = false;
    const poll = async () => {
      try {
        const response = await fetch("/api/images/progress", { cache: "no-store" });
        if (!response.ok || stopped) {
          return;
        }
        const progress = await response.json();
        if (!progress.active || progress.story_id !== 0 || progress.message_id !== 0) {
          return;
        }
        const stepText = progress.total_steps
          ? ` (${progress.step}/${progress.total_steps})`
          : "";
        elements.imageLabProgress.textContent =
          `${progress.stage}: ${progress.percent}%${stepText}`;
      } catch (error) {
        return;
      }
    };
    const timer = window.setInterval(poll, 600);
    poll();
    return () => {
      stopped = true;
      window.clearInterval(timer);
    };
  }

  async function generateImageLabImage() {
    if (state.generatingImageLab) {
      return;
    }
    state.generatingImageLab = true;
    elements.imageLabGenerateButton.disabled = true;
    elements.imageLabStatus.textContent = "";
    elements.imageLabProgress.textContent = "Starting image job...";
    const stopProgress = pollImageLabProgress();
    const body = {
      engine: elements.imageLabEngineSelect.value,
      prompt: elements.imageLabPrompt.value,
      negative_prompt: elements.imageLabNegativePrompt.value,
      width: Number(elements.imageLabWidth.value),
      height: Number(elements.imageLabHeight.value),
      steps: Number(elements.imageLabSteps.value),
      cfg: Number(elements.imageLabCfg.value),
      sampler: elements.imageLabSampler.value,
      scheduler: elements.imageLabScheduler.value,
      reference_images: imageLabEngine()?.supports_references
        ? state.imageLabReferences.map((reference) => reference.filename)
        : [],
      reference_weight: Number(elements.imageLabReferenceWeight.value),
    };
    if (!elements.imageLabRandomSeed.checked && elements.imageLabSeed.value !== "") {
      body.seed = Number(elements.imageLabSeed.value);
    }
    try {
      const run = await request("/api/image-lab/generate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      elements.imageLabResult.hidden = false;
      elements.imageLabResultImage.src = run.url;
      elements.imageLabResultSettings.textContent =
        `${run.engine} | ${run.width}x${run.height} | ${run.steps} steps | ` +
        `CFG/guidance ${run.cfg} | ${run.sampler}/${run.scheduler} | seed ${run.seed}\n` +
        `Prompt: ${run.prompt}\nNegative prompt: ${run.negative_prompt}\n` +
        `References: ${run.reference_images.join(", ") || "none"} | ` +
        `weight ${run.reference_weight}`;
      elements.imageLabSeed.value = run.seed;
      elements.imageLabRandomSeed.checked = false;
      elements.imageLabProgress.textContent = `Complete in ${run.elapsed_seconds.toFixed(1)}s`;
      await loadImageLabHistory();
    } catch (error) {
      elements.imageLabStatus.textContent = error.message || "Image generation failed.";
      elements.imageLabProgress.textContent = "";
    } finally {
      stopProgress();
      state.generatingImageLab = false;
      elements.imageLabGenerateButton.disabled = false;
    }
  }

  async function openImageLab() {
    elements.imageLabPanel.hidden = false;
    elements.imageLabButton.setAttribute("aria-expanded", "true");
    elements.playerProfilePanel.hidden = true;
    elements.playerProfileButton.setAttribute("aria-expanded", "false");
    elements.newStoryForm.hidden = true;
    setChatHeadingHidden(false);
    syncSidebarFormLayout();
    try {
      await loadImageLabEngines();
      await loadImageLabHistory();
    } catch (error) {
      elements.imageLabStatus.textContent = error.message || "Could not load Image Lab.";
    }
  }

  function selectedReplyLength() {
    return elements.replyLengthSelect ? elements.replyLengthSelect.value : "normal";
  }

  if (elements.replyLengthSelect) {
    try {
      const savedLength = window.localStorage.getItem("jiraiya-sense:reply-length");
      if (savedLength && ["short", "normal", "detailed"].includes(savedLength)) {
        elements.replyLengthSelect.value = savedLength;
      }
    } catch (error) {
      // Ignore storage failures in private browsing.
    }
    elements.replyLengthSelect.addEventListener("change", () => {
      try {
        window.localStorage.setItem(
          "jiraiya-sense:reply-length",
          elements.replyLengthSelect.value,
        );
      } catch (error) {
        // Ignore storage failures.
      }
    });
  }

  function syncMessageEditButtons() {
    const disabled = !state.story || state.sending;
    for (const editButton of elements.transcript.querySelectorAll(
      ".edit-message-button",
    )) {
      editButton.disabled = disabled;
    }
  }

  function setComposerEnabled(enabled) {
    elements.messageInput.disabled = !enabled || state.sending;
    elements.sendButton.disabled = !enabled || state.sending;
    syncMessageEditButtons();
  }

  function renderStoryList() {
    elements.storyList.replaceChildren();
    if (state.stories.length === 0) {
      const empty = document.createElement("li");
      empty.className = "story-empty";
      empty.textContent = "No stories yet.";
      elements.storyList.append(empty);
      return;
    }

    for (const story of state.stories) {
      const item = document.createElement("li");
      const button = document.createElement("button");
      button.className = "story-item";
      button.type = "button";
      button.textContent = story.title;
      button.classList.toggle(
        "active",
        Boolean(state.story && state.story.id === story.id),
      );
      button.addEventListener("click", () => openStory(story.id));
      item.append(button);
      elements.storyList.append(item);
    }
  }

  async function refreshStories() {
    try {
      const data = await request("/api/stories");
      state.stories = data.stories;
      renderStoryList();
    } catch (error) {
      return;
    }
  }

  function renderMessages(options = {}) {
    const preserveScroll = Boolean(options && options.preserveScroll);
    const previousScrollTop = elements.transcript.scrollTop;
    elements.transcript.replaceChildren();
    let activeEditInput = null;
    for (const message of state.messages) {
      const bubble = document.createElement("article");
      bubble.className = `message ${message.role}`;

      const header = document.createElement("div");
      header.className = "message-header";
      const role = document.createElement("span");
      role.textContent = message.role === "user" ? "You" : "Assistant";
      header.append(role);
      bubble.append(header);

      const isEditing = state.editingMessageId === message.id;
      if (isEditing) {
        const editForm = document.createElement("form");
        editForm.className = "message-edit-form";

        const editInput = document.createElement("textarea");
        editInput.className = "message-edit-input";
        editInput.rows = Math.min(12, Math.max(3, (message.content || "").split("\n").length + 1));
        editInput.value = message.content || "";
        editInput.setAttribute("aria-label", "Edit message");
        editInput.addEventListener("keydown", (event) => {
          if (event.key === "Escape") {
            event.preventDefault();
            cancelEditMessage();
          }
        });

        const editActions = document.createElement("div");
        editActions.className = "message-edit-actions";

        const saveButton = document.createElement("button");
        saveButton.type = "submit";
        saveButton.className = "button button-primary save-message-edit-button";
        saveButton.textContent =
          message.role === "user" ? "Save & resubmit" : "Save";

        const cancelButton = document.createElement("button");
        cancelButton.type = "button";
        cancelButton.className = "button button-secondary cancel-message-edit-button";
        cancelButton.textContent = "Cancel";
        cancelButton.addEventListener("click", cancelEditMessage);

        editActions.append(saveButton, cancelButton);
        editForm.append(editInput, editActions);
        editForm.addEventListener("submit", (event) => {
          event.preventDefault();
          saveEditedMessage(message, editInput.value, saveButton, cancelButton);
        });
        bubble.append(editForm);
        activeEditInput = editInput;
      } else {
        const content = document.createElement("p");
        content.className = "message-content";
        content.textContent = message.content;
        bubble.append(content);
      }

      if (message.role === "assistant") {
        if (message.image_path) {
          const image = document.createElement("img");
          image.className = "message-image";
          image.src = message.image_path.startsWith("/")
            ? message.image_path
            : `/api/images/${encodeURIComponent(message.image_path)}`;
          image.alt = "Generated scene illustration";
          image.loading = "lazy";
          const refInfo = imageReferencesFor(image.src, message);
          image.addEventListener("click", () => {
            elements.lightboxImage.src = image.src;
            showLightboxCaption(imagePromptFor(image.src, message), refInfo);
            elements.imageLightbox.hidden = false;
          });
          bubble.append(image);

          const refNote = formatImageReferencesNote(refInfo);
          if (refNote) {
            const note = document.createElement("p");
            note.className = refNote.warning
              ? "message-image-references is-warning"
              : "message-image-references";
            note.textContent = refNote.text;
            bubble.append(note);
          }
        }

        const photoButton = document.createElement("button");
        photoButton.type = "button";
        photoButton.className = "button button-secondary generate-photo-button";
        photoButton.textContent = message.image_path ? "Regenerate photo" : "Generate photo";
        photoButton.disabled = state.generatingImage;
        photoButton.addEventListener("click", () => generatePhoto(message, photoButton));
        bubble.append(photoButton);
      }

      const actions = document.createElement("div");
      actions.className = "message-actions";

      if (!isEditing) {
        const edit = document.createElement("button");
        edit.className = "edit-message-button";
        edit.type = "button";
        edit.textContent = "Edit";
        edit.disabled = state.sending;
        edit.addEventListener("click", () => startEditMessage(message.id));
        actions.append(edit);
      }

      const rollback = document.createElement("button");
      rollback.className = "rollback-button";
      rollback.type = "button";
      rollback.textContent = "Rollback here";
      rollback.addEventListener("click", () => rollbackTo(message.id));
      actions.append(rollback);

      bubble.append(actions);
      elements.transcript.append(bubble);
    }
    if (preserveScroll) {
      elements.transcript.scrollTop = previousScrollTop;
      lastTranscriptScrollTop = Math.max(0, elements.transcript.scrollTop);
    } else {
      scrollTranscriptToBottom();
    }
    if (activeEditInput) {
      activeEditInput.focus();
      activeEditInput.setSelectionRange(
        activeEditInput.value.length,
        activeEditInput.value.length,
      );
    }
    syncMessageEditButtons();
    syncSidebarFormLayout();
  }

  function startEditMessage(messageId) {
    if (state.sending) {
      return;
    }
    state.editingMessageId = messageId;
    renderMessages({ preserveScroll: true });
  }

  function cancelEditMessage() {
    if (state.editingMessageId === null) {
      return;
    }
    state.editingMessageId = null;
    renderMessages({ preserveScroll: true });
  }

  async function saveEditedMessage(message, nextContent, saveButton, cancelButton) {
    if (!state.story || state.sending) {
      return;
    }
    if (!nextContent || !nextContent.trim()) {
      showError("Message content cannot be blank.");
      return;
    }
    if (message.role === "user") {
      await resubmitEditedUserMessage(message, nextContent);
      return;
    }
    saveButton.disabled = true;
    cancelButton.disabled = true;
    saveButton.textContent = "Saving...";
    try {
      const data = await request(
        `/api/stories/${state.story.id}/messages/${message.id}`,
        {
          method: "PATCH",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ content: nextContent }),
        },
      );
      state.story = data.story;
      const index = state.messages.findIndex((item) => item.id === message.id);
      if (index !== -1) {
        state.messages[index] = data.message;
      }
      state.editingMessageId = null;
      renderMessages({ preserveScroll: true });
      await refreshStories();
    } catch (error) {
      saveButton.disabled = false;
      cancelButton.disabled = false;
      saveButton.textContent = "Save";
    }
  }

  async function resubmitEditedUserMessage(message, nextContent) {
    const previousMessages = state.messages.slice();
    const targetIndex = previousMessages.findIndex((item) => item.id === message.id);
    if (targetIndex === -1) {
      return;
    }

    state.sending = true;
    state.editingMessageId = null;
    setComposerEnabled(true);
    clearError();

    // Show messages strictly before the edited turn, followed by the edited
    // user bubble and a live streaming assistant bubble.
    state.messages = previousMessages.slice(0, targetIndex);
    renderMessages();

    const userBubble = document.createElement("article");
    userBubble.className = "message user";
    const userHeader = document.createElement("div");
    userHeader.className = "message-header";
    const userRole = document.createElement("span");
    userRole.textContent = "You";
    userHeader.append(userRole);
    const userContent = document.createElement("p");
    userContent.className = "message-content";
    userContent.textContent = nextContent;
    userBubble.append(userHeader, userContent);

    const assistantBubble = document.createElement("article");
    assistantBubble.className = "message assistant";
    const assistantHeader = document.createElement("div");
    assistantHeader.className = "message-header";
    const assistantRole = document.createElement("span");
    assistantRole.textContent = "Assistant";
    assistantHeader.append(assistantRole);
    const assistantContent = document.createElement("p");
    assistantContent.className = "message-content";
    assistantContent.textContent = "Writing...";
    assistantBubble.append(assistantHeader, assistantContent);

    elements.transcript.append(userBubble, assistantBubble);
    scrollTranscriptToBottom();

    const restorePrevious = (detail) => {
      state.sending = false;
      state.messages = previousMessages;
      renderMessages({ preserveScroll: true });
      if (detail) {
        showError(detail);
      }
    };

    try {
      let response;
      try {
        response = await fetch(
          `/api/stories/${state.story.id}/messages/${message.id}/edit/stream`,
          {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              content: nextContent,
              reply_length: selectedReplyLength(),
            }),
          },
        );
      } catch (error) {
        restorePrevious(
          "Unable to reach the server. Check your connection and try again.",
        );
        return;
      }

      if (!response.ok) {
        let data = {};
        try {
          data = await response.json();
        } catch (error) {
          data = {};
        }
        const detail =
          typeof data.detail === "string" ? data.detail : "Request failed.";
        restorePrevious(detail);
        return;
      }

      if (!response.body || typeof response.body.getReader !== "function") {
        throw new Error("This browser cannot read streaming responses.");
      }

      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";
      let firstDelta = true;
      let terminal = false;

      function handleEvent(block) {
        const normalized = block.replace(/\r\n/g, "\n");
        let eventName = "";
        const dataLines = [];
        for (const line of normalized.split("\n")) {
          if (line.startsWith("event:")) {
            eventName = line.slice("event:".length).trim();
          } else if (line.startsWith("data:")) {
            dataLines.push(line.slice("data:".length).replace(/^ /, ""));
          }
        }
        if (!eventName || dataLines.length === 0) {
          return;
        }

        let data;
        try {
          data = JSON.parse(dataLines.join("\n"));
        } catch (error) {
          terminal = true;
          restorePrevious("Received an invalid reply from the server.");
          return;
        }

        if (eventName === "delta") {
          if (typeof data.content === "string" && data.content) {
            if (firstDelta) {
              assistantContent.textContent = data.content;
              firstDelta = false;
            } else {
              assistantContent.textContent += data.content;
            }
            scrollTranscriptToBottom();
          }
        } else if (eventName === "done") {
          terminal = true;
          state.sending = false;
          state.story = data.story;
          state.messages = Array.isArray(data.messages)
            ? data.messages
            : previousMessages
                .slice(0, targetIndex)
                .concat([data.user_message, data.assistant_message]);
          renderMessages();
          refreshStories();
        } else if (eventName === "error") {
          terminal = true;
          const detail =
            typeof data.detail === "string"
              ? data.detail
              : "The reply could not be completed.";
          restorePrevious(detail);
        }
      }

      while (true) {
        const { value, done } = await reader.read();
        if (done) {
          break;
        }
        buffer += decoder.decode(value, { stream: true });
        buffer = buffer.replace(/\r\n/g, "\n");

        let separatorIndex = buffer.indexOf("\n\n");
        while (separatorIndex !== -1) {
          const block = buffer.slice(0, separatorIndex);
          buffer = buffer.slice(separatorIndex + 2);
          handleEvent(block);
          separatorIndex = buffer.indexOf("\n\n");
        }
      }

      buffer += decoder.decode();
      buffer = buffer.replace(/\r\n/g, "\n");
      if (buffer.trim()) {
        handleEvent(buffer);
      }

      if (!terminal) {
        restorePrevious("The reply ended without a complete response.");
      }
    } catch (error) {
      restorePrevious(
        typeof error.message === "string" && error.message
          ? error.message
          : "Unable to stream a reply. Please try again.",
      );
    } finally {
      state.sending = false;
      setComposerEnabled(Boolean(state.story));
    }
  }

  function startImageProgressPolling(message, button) {
    let stopped = false;
    const poll = async () => {
      try {
        const response = await fetch("/api/images/progress", { cache: "no-store" });
        if (!response.ok) {
          return;
        }
        const progress = await response.json();
        if (
          stopped ||
          !progress.active ||
          (progress.message_id !== null && progress.message_id !== message.id)
        ) {
          return;
        }
        const percent = progress.percent;
        if (progress.stage === "prompting") {
          button.textContent = `Writing prompt… ${percent}%`;
        } else if (progress.stage === "unloading") {
          button.textContent = `Freeing VRAM… ${percent}%`;
        } else if (progress.stage === "rendering") {
          const steps = progress.total_steps
            ? ` (${progress.step}/${progress.total_steps})`
            : "";
          button.textContent = `Rendering… ${percent}%${steps}`;
        } else if (progress.stage === "saving") {
          button.textContent = `Saving… ${percent}%`;
        }
      } catch (error) {
        return;
      }
    };
    const timer = window.setInterval(poll, 600);
    poll();
    return () => {
      stopped = true;
      window.clearInterval(timer);
    };
  }

  async function generatePhoto(message, button) {
    if (state.generatingImage || !state.story) {
      return;
    }
    state.generatingImage = true;
    const originalLabel = message.image_path ? "Regenerate photo" : "Generate photo";
    for (const photoButton of elements.transcript.querySelectorAll(".generate-photo-button")) {
      photoButton.disabled = true;
    }
    button.textContent = "Freeing VRAM & generating...";
    const stopProgress = startImageProgressPolling(message, button);
    try {
      const data = await request(
        `/api/stories/${message.story_id}/messages/${message.id}/image`,
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: "{}",
        },
      );
      if (data.image_url && typeof data.positive_prompt === "string") {
        rememberImagePrompt(data.image_url, data.positive_prompt);
      }
      if (data.image_url) {
        rememberImageReferences(data.image_url, {
          characters: Array.isArray(data.reference_characters)
            ? data.reference_characters
            : [],
          skipped: Array.isArray(data.skipped_reference_characters)
            ? data.skipped_reference_characters
            : [],
          status:
            typeof data.ip_adapter_status === "string"
              ? data.ip_adapter_status
              : "",
        });
      }
      if (state.story && state.story.id === message.story_id) {
        const messageIndex = state.messages.findIndex((item) => item.id === message.id);
        if (messageIndex !== -1) {
          state.messages[messageIndex] = data.message;
          renderMessages();
        }
      }
    } catch (error) {
      if (error.status === 503) {
        showError("ComfyUI isn't running on the PC. Start ComfyUI and try again.");
      } else if (error.status === 409) {
        showError("A photo is already being generated. Try again in a moment.");
      } else {
        showError(error.message || "Unable to generate a photo. Please try again.");
      }
    } finally {
      stopProgress();
      state.generatingImage = false;
      for (const photoButton of elements.transcript.querySelectorAll(".generate-photo-button")) {
        photoButton.disabled = false;
      }
      if (button.isConnected) {
        button.disabled = false;
        button.textContent = originalLabel;
      }
    }
  }

  // Positive prompts used for generated photos, keyed by image URL, so the
  // lightbox can show what ComfyUI was asked to draw. Kept in this browser.
  const IMAGE_PROMPT_STORAGE_PREFIX = "jiraiya-sense:image-prompt:";
  const IMAGE_REF_STORAGE_PREFIX = "jiraiya-sense:image-references:";

  function rememberImageReferences(imageUrl, info) {
    const key = imageKey(imageUrl);
    state.imageReferences[key] = info;
    try {
      window.localStorage.setItem(
        IMAGE_REF_STORAGE_PREFIX + key,
        JSON.stringify(info),
      );
    } catch (error) {
      // Storage may be unavailable (private mode); the in-memory copy still works.
    }
  }

  function imageReferencesFor(imageUrl, message) {
    if (
      message &&
      typeof message.image_references === "string" &&
      message.image_references.trim()
    ) {
      const characters = message.image_references
        .split(",")
        .map((item) => item.trim())
        .filter(Boolean);
      if (characters.length > 0) {
        return { characters, skipped: [], status: "used" };
      }
    }
    const key = imageKey(imageUrl);
    if (state.imageReferences[key]) {
      return state.imageReferences[key];
    }
    try {
      const raw = window.localStorage.getItem(IMAGE_REF_STORAGE_PREFIX + key);
      if (raw) {
        return JSON.parse(raw);
      }
    } catch (error) {
      return null;
    }
    return null;
  }

  function formatImageReferencesNote(refInfo) {
    if (!refInfo) {
      return null;
    }
    const used = Array.isArray(refInfo.characters)
      ? refInfo.characters.filter(Boolean)
      : [];
    if (used.length > 0) {
      const label = used.length === 1 ? "Reference portrait" : "Reference portraits";
      return { text: `${label}: ${used.join(", ")}`, warning: false };
    }
    const skipped = Array.isArray(refInfo.skipped)
      ? refInfo.skipped.filter(Boolean)
      : [];
    if (skipped.length > 0) {
      const reason =
        refInfo.status === "unavailable"
          ? "IP-Adapter not loaded in ComfyUI"
          : "IP-Adapter fallback";
      return {
        text: `Reference portrait skipped (${reason}): ${skipped.join(", ")}`,
        warning: true,
      };
    }
    return null;
  }

  function rememberImagePrompt(imageUrl, prompt) {
    const key = imageKey(imageUrl);
    state.imagePrompts[key] = prompt;
    try {
      window.localStorage.setItem(IMAGE_PROMPT_STORAGE_PREFIX + key, prompt);
    } catch (error) {
      // Storage may be unavailable (private mode); the in-memory copy still works.
    }
  }

  function imagePromptFor(imageUrl, message) {
    // The prompt saved with the photo in the database wins, so the caption
    // works after reloads and on other devices; localStorage is a fallback.
    if (
      message &&
      typeof message.image_prompt === "string" &&
      message.image_prompt.trim()
    ) {
      return message.image_prompt.trim();
    }
    const key = imageKey(imageUrl);
    if (state.imagePrompts[key]) {
      return state.imagePrompts[key];
    }
    try {
      return window.localStorage.getItem(IMAGE_PROMPT_STORAGE_PREFIX + key) || "";
    } catch (error) {
      return "";
    }
  }

  function imageKey(imageUrl) {
    try {
      return new URL(imageUrl, window.location.href).pathname;
    } catch (error) {
      return String(imageUrl);
    }
  }

  function showLightboxCaption(prompt, refInfo) {
    let caption = document.getElementById("lightbox-caption");
    if (!caption) {
      caption = document.createElement("p");
      caption.id = "lightbox-caption";
      caption.className = "lightbox-caption";
      elements.imageLightbox.append(caption);
    }
    const parts = [];
    const refNote = formatImageReferencesNote(refInfo);
    if (refNote) {
      parts.push(refNote.text);
    }
    if (prompt) {
      parts.push(`Prompt: ${prompt}`);
    }
    caption.textContent = parts.join(" — ");
    caption.hidden = parts.length === 0;
  }

  function closeLightbox() {
    elements.imageLightbox.hidden = true;
    elements.lightboxImage.src = "";
    showLightboxCaption("");
  }

  let openStoryRequestSeq = 0;

  async function openStory(storyId) {
    const requestSeq = ++openStoryRequestSeq;
    try {
      const data = await request(`/api/stories/${storyId}`);
      if (requestSeq !== openStoryRequestSeq) {
        return;
      }
      state.story = data.story;
      state.messages = data.messages;
      state.characters = data.characters || [];
      state.editingMessageId = null;
      elements.activeStoryTitle.textContent = data.story.title;
      elements.storyDetailsPanel.hidden = true;
      elements.storyDetailsButton.setAttribute("aria-expanded", "false");
      elements.storyMemoryStatus.textContent = "";
      if (elements.storyBibleStatus) {
        elements.storyBibleStatus.textContent = "";
      }
      elements.editSetupPrompt.value = data.story.setup_prompt || "";
      elements.editStoryMemory.value = data.story.story_memory || "";
      elements.editVisualStyle.value = data.story.visual_style || "photorealistic";
      if (elements.editArtEngine) {
        elements.editArtEngine.value = data.story.image_engine || "";
      }
      if (elements.editModelSelect) {
        syncStoryModelSelect(data.story.model || "");
      }
      resetCharacterForm();
      elements.emptyState.hidden = true;
      elements.chatView.hidden = false;
      elements.newStoryForm.hidden = true;
      if (elements.playerProfilePanel) {
        elements.playerProfilePanel.hidden = true;
        if (elements.playerProfileButton) {
          elements.playerProfileButton.setAttribute("aria-expanded", "false");
        }
      }
      syncSidebarFormLayout();
      renderStoryBible();
      renderCharacters();
      renderMessages();
      setComposerEnabled(true);
      renderStoryList();
      revealChatHeading();
    } catch (error) {
      return;
    }
  }

  function formatModelDisplayName(rawName) {
    const cleaned = (rawName || "").trim();
    if (!cleaned) {
      return "";
    }
    const colonIndex = cleaned.lastIndexOf(":");
    const hasTag = colonIndex > cleaned.lastIndexOf("/");
    let base = hasTag ? cleaned.slice(0, colonIndex) : cleaned;
    const tag = hasTag ? cleaned.slice(colonIndex + 1).trim() : "";
    const slashIndex = base.lastIndexOf("/");
    if (slashIndex !== -1) {
      base = base.slice(slashIndex + 1);
    }
    const underscoreIndex = base.indexOf("_");
    if (underscoreIndex > 0 && underscoreIndex < base.length - 1) {
      base = base.slice(underscoreIndex + 1);
    }
    base = base.replace(/[-_]?gguf$/i, "").replace(/[-_]+/g, " ").trim();
    if (!base) {
      return cleaned;
    }
    if (tag && tag.toLowerCase() !== "latest") {
      return `${base} (${tag})`;
    }
    return base;
  }

  function artEngineLabel(engine) {
    return (engine || "").toLowerCase() === "flux" ? "Flux.1" : "SDXL";
  }

  function updateArtEngineDefaultLabels() {
    const label = `Server default (${artEngineLabel(state.serverArtEngine)})`;
    for (const select of [elements.artEngineSelect, elements.editArtEngine]) {
      if (!select) {
        continue;
      }
      const defaultOpt = select.querySelector('option[value=""]');
      if (defaultOpt) {
        defaultOpt.textContent = label;
      }
    }
  }

  async function loadArtEngineInfo() {
    try {
      const response = await fetch("/api/images/health", { cache: "no-store" });
      if (!response.ok) {
        return;
      }
      const data = await response.json();
      if (data && typeof data.engine === "string" && data.engine.trim()) {
        state.serverArtEngine = data.engine.trim().toLowerCase();
        updateArtEngineDefaultLabels();
      }
    } catch (error) {
      return;
    }
  }

  function populateModelOptions(selectEl, models, defaultModelName) {
    if (!selectEl) {
      return;
    }
    const defaultOption = document.createElement("option");
    defaultOption.value = "";
    const friendlyDefault = formatModelDisplayName(defaultModelName);
    defaultOption.textContent = friendlyDefault
      ? `Server default (${friendlyDefault})`
      : "Server default (narrative model)";
    selectEl.replaceChildren(defaultOption);
    for (const model of models) {
      const option = document.createElement("option");
      option.value = model;
      option.textContent = formatModelDisplayName(model);
      selectEl.append(option);
    }
  }

  function syncStoryModelSelect(selectedModel) {
    if (!elements.editModelSelect) {
      return;
    }
    const models = state.installedModels.slice();
    if (selectedModel && !models.includes(selectedModel)) {
      models.push(selectedModel);
    }
    populateModelOptions(elements.editModelSelect, models, state.preferredModel);
    elements.editModelSelect.value = selectedModel || "";
  }

  async function loadModels() {
    try {
      const data = await request("/api/models");
      state.installedModels = Array.isArray(data.models) ? data.models.slice() : [];
      if (data.models.includes(data.default_model)) {
        state.preferredModel = data.default_model;
      } else if (data.models.length > 0) {
        state.preferredModel = data.models[0];
      } else {
        state.preferredModel = "";
      }
      populateModelOptions(elements.modelSelect, data.models, state.preferredModel);
      elements.modelSelect.value = state.preferredModel;
      syncStoryModelSelect(state.story ? state.story.model || "" : "");
      if (elements.modelSelectorGroup) {
        elements.modelSelectorGroup.hidden = data.models.length <= 1;
      }
    } catch (error) {
      elements.modelSelect.replaceChildren();
      const defaultOption = document.createElement("option");
      defaultOption.value = "";
      defaultOption.textContent = "Server default (narrative model)";
      elements.modelSelect.append(defaultOption);
    }
  }

  let initialCharacterSequence = 0;

  function resetInitialCharacters() {
    if (elements.initialCharactersList) {
      elements.initialCharactersList.replaceChildren();
    }
  }

  function addInitialCharacterRow() {
    if (!elements.initialCharactersList) {
      return;
    }

    initialCharacterSequence += 1;
    const row = document.createElement("div");
    row.className = "initial-character-row";

    const nameLabel = document.createElement("label");
    nameLabel.textContent = "Name";
    const nameInput = document.createElement("input");
    nameInput.type = "text";
    nameInput.className = "initial-character-name";
    nameInput.maxLength = 200;
    nameInput.id = `initial-character-name-${initialCharacterSequence}`;
    nameLabel.htmlFor = nameInput.id;

    const notesLabel = document.createElement("label");
    notesLabel.textContent = "Personality & role";
    const notesInput = document.createElement("textarea");
    notesInput.className = "initial-character-notes";
    notesInput.rows = 2;
    notesInput.placeholder =
      "Who they are, how they act, relationship to the story";
    notesInput.id = `initial-character-notes-${initialCharacterSequence}`;
    notesLabel.htmlFor = notesInput.id;

    const appearanceLabel = document.createElement("label");
    appearanceLabel.textContent = "Appearance (for photos)";
    const appearanceInput = document.createElement("textarea");
    appearanceInput.className = "initial-character-appearance";
    appearanceInput.rows = 2;
    appearanceInput.placeholder =
      "Physical traits: hair, eyes, build, outfit (used for photos)";
    appearanceInput.id =
      `initial-character-appearance-${initialCharacterSequence}`;
    appearanceLabel.htmlFor = appearanceInput.id;

    const removeButton = document.createElement("button");
    removeButton.type = "button";
    removeButton.className =
      "button button-secondary initial-character-remove";
    removeButton.textContent = "Remove";
    removeButton.addEventListener("click", () => row.remove());

    row.append(
      nameLabel,
      nameInput,
      notesLabel,
      notesInput,
      appearanceLabel,
      appearanceInput,
      removeButton,
    );
    elements.initialCharactersList.append(row);
    nameInput.focus();
  }

  async function createStory(event) {
    event.preventDefault();
    const body = {
      title: elements.titleInput.value,
      setup_prompt: elements.setupInput.value,
      visual_style: elements.styleSelect.value,
    };
    if (elements.structureSelect && elements.structureSelect.value) {
      body.structure_mode = elements.structureSelect.value;
    }
    if (elements.artEngineSelect && elements.artEngineSelect.value) {
      body.image_engine = elements.artEngineSelect.value;
    }
    if (elements.modelSelect.value) {
      body.model = elements.modelSelect.value;
    }
    if (elements.artEngineSelect && elements.artEngineSelect.value) {
      body.image_engine = elements.artEngineSelect.value;
    }
    const characters = [];
    if (elements.initialCharactersList) {
      for (const row of elements.initialCharactersList.querySelectorAll(
        ".initial-character-row",
      )) {
        const name =
          row.querySelector(".initial-character-name")?.value.trim() || "";
        if (!name) {
          continue;
        }
        characters.push({
          name,
          notes:
            row.querySelector(".initial-character-notes")?.value.trim() || "",
          appearance:
            row.querySelector(".initial-character-appearance")?.value.trim() ||
            "",
        });
      }
    }
    if (characters.length > 0) {
      body.characters = characters;
    }
    try {
      const data = await request("/api/stories", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      elements.newStoryForm.reset();
      resetInitialCharacters();
      elements.modelSelect.value = state.preferredModel;
      elements.newStoryForm.hidden = true;
      syncSidebarFormLayout();
      await refreshStories();
      await openStory(data.story.id);
    } catch (error) {
      return;
    }
  }

  async function createSurpriseStory(button) {
    const body = {};
    const selectedModel =
      (elements.modelSelect && elements.modelSelect.value) || state.preferredModel;
    if (selectedModel) {
      body.model = selectedModel;
    }
    const concept = elements.surpriseConceptInput.value.trim();
    if (concept) {
      body.concept = concept;
    }
    if (elements.styleSelect.value !== formSessionDefaultStyle) {
      body.visual_style = elements.styleSelect.value;
    }
    if (elements.structureSelect && elements.structureSelect.value) {
      body.structure_mode = elements.structureSelect.value;
    }
    if (elements.artEngineSelect && elements.artEngineSelect.value) {
      body.image_engine = elements.artEngineSelect.value;
    }

    button.disabled = true;
    button.textContent = "Dreaming...";
    try {
      const data = await request("/api/stories/surprise", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      await refreshStories();
      elements.newStoryForm.reset();
      elements.newStoryForm.hidden = true;
      syncSidebarFormLayout();
      elements.surpriseConceptInput.value = "";
      resetInitialCharacters();
      elements.modelSelect.value = state.preferredModel;
      await openStory(data.story.id);
    } catch (error) {
      return;
    } finally {
      button.disabled = false;
      button.textContent = "Generate from concept";
    }
  }

  async function deleteStory() {
    if (!state.story || !confirm("Delete this story and all of its messages?")) {
      return;
    }
    try {
      await request(`/api/stories/${state.story.id}`, { method: "DELETE" });
      state.story = null;
      state.messages = [];
      state.characters = [];
      state.editingMessageId = null;
      elements.storyDetailsPanel.hidden = true;
      elements.storyDetailsButton.setAttribute("aria-expanded", "false");
      resetCharacterForm();
      elements.chatView.hidden = true;
      elements.emptyState.hidden = false;
      syncSidebarFormLayout();
      setComposerEnabled(false);
      renderMessages();
      await refreshStories();
    } catch (error) {
      return;
    }
  }

  async function rollbackTo(messageId) {
    if (!state.story || !confirm("Roll back the story to this message?")) {
      return;
    }
    try {
      const data = await request(`/api/stories/${state.story.id}/rollback`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ message_id: messageId }),
      });
      state.story = data.story;
      state.messages = data.messages;
      state.editingMessageId = null;
      elements.activeStoryTitle.textContent = data.story.title;
      renderMessages();
      await refreshStories();
    } catch (error) {
      return;
    }
  }

  function resetCharacterForm() {
    state.editingCharacterId = null;
    elements.characterForm.reset();
    elements.saveCharacterButton.textContent = "Add character";
    elements.cancelCharacterButton.hidden = true;
  }

  function portraitUrl(referencePath) {
    if (!referencePath) {
      return "";
    }
    return referencePath.startsWith("/")
      ? referencePath
      : `/api/images/${encodeURIComponent(referencePath)}`;
  }

  function openLightbox(src, prompt) {
    elements.lightboxImage.src = src;
    showLightboxCaption(prompt || "");
    elements.imageLightbox.hidden = false;
  }

  function startPortraitProgressPolling(button) {
    let stopped = false;
    const poll = async () => {
      try {
        const response = await fetch("/api/images/progress", { cache: "no-store" });
        if (!response.ok) {
          return;
        }
        const progress = await response.json();
        if (stopped || !progress.active || progress.message_id !== null) {
          return;
        }
        const percent = progress.percent;
        if (progress.stage === "unloading") {
          button.textContent = `Freeing VRAM… ${percent}%`;
        } else if (progress.stage === "rendering") {
          const steps = progress.total_steps
            ? ` (${progress.step}/${progress.total_steps})`
            : "";
          button.textContent = `Rendering… ${percent}%${steps}`;
        } else if (progress.stage === "saving") {
          button.textContent = `Saving… ${percent}%`;
        }
      } catch (error) {
        return;
      }
    };
    const timer = window.setInterval(poll, 600);
    poll();
    return () => {
      stopped = true;
      window.clearInterval(timer);
    };
  }

  async function generateCharacterPortrait(character, button) {
    if (!state.story) {
      return;
    }
    button.disabled = true;
    const originalLabel = button.textContent;
    button.textContent = "Freeing VRAM & generating...";
    const stopProgress = startPortraitProgressPolling(button);
    try {
      await request(
        `/api/stories/${state.story.id}/characters/${character.id}/portrait`,
        { method: "POST" },
      );
      await refreshCharacters();
    } catch (error) {
      return;
    } finally {
      stopProgress();
      button.disabled = false;
      button.textContent = originalLabel;
    }
  }

  async function uploadCharacterPortrait(character, file, button) {
    if (!state.story || !file) {
      return;
    }
    button.disabled = true;
    const originalLabel = button.textContent;
    button.textContent = "Uploading...";
    try {
      await request(
        `/api/stories/${state.story.id}/characters/${character.id}/portrait/upload`,
        {
          method: "POST",
          headers: { "Content-Type": file.type || "application/octet-stream" },
          body: file,
        },
      );
      await refreshCharacters();
    } catch (error) {
      return;
    } finally {
      button.disabled = false;
      button.textContent = originalLabel;
    }
  }

  async function removeCharacterPortrait(character) {
    if (!state.story) {
      return;
    }
    try {
      await request(
        `/api/stories/${state.story.id}/characters/${character.id}/portrait`,
        { method: "DELETE" },
      );
      await refreshCharacters();
    } catch (error) {
      return;
    }
  }

  function renderPlayerProfile(profile) {
    state.playerProfile = profile || null;
    if (!elements.playerProfilePanel || !profile) {
      return;
    }
    elements.playerNameInput.value = profile.name || "";
    elements.playerRoleInput.value = profile.role || "Player";
    elements.playerAppearanceInput.value = profile.appearance || "";
    elements.playerNotesInput.value = profile.notes || "";
    if (elements.playerPreferencesInput) {
      elements.playerPreferencesInput.value = profile.story_preferences || "";
    }
    const url = portraitUrl(profile.reference_image_path);
    if (url) {
      elements.playerProfilePortrait.src = url;
      elements.playerProfilePortrait.hidden = false;
      elements.playerRemovePortraitButton.hidden = false;
    } else {
      elements.playerProfilePortrait.src = "";
      elements.playerProfilePortrait.hidden = true;
      elements.playerRemovePortraitButton.hidden = true;
    }
  }

  async function loadPlayerProfile() {
    try {
      const data = await request("/api/player-profile");
      renderPlayerProfile(data.player_profile);
    } catch (error) {
      return;
    }
  }

  async function savePlayerProfile(event) {
    event.preventDefault();
    try {
      const data = await request("/api/player-profile", {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          name: elements.playerNameInput.value,
          role: elements.playerRoleInput.value,
          appearance: elements.playerAppearanceInput.value,
          notes: elements.playerNotesInput.value,
          story_preferences: elements.playerPreferencesInput
            ? elements.playerPreferencesInput.value
            : "",
        }),
      });
      renderPlayerProfile(data.player_profile);
      elements.playerProfileStatus.textContent = "Saved";
      window.setTimeout(() => {
        elements.playerProfileStatus.textContent = "";
      }, 3000);
    } catch (error) {
      return;
    }
  }

  async function generatePlayerPortrait() {
    const button = elements.playerGeneratePortraitButton;
    button.disabled = true;
    const originalLabel = button.textContent;
    button.textContent = "Freeing VRAM & generating...";
    const stopProgress = startPortraitProgressPolling(button);
    try {
      const data = await request("/api/player-profile/portrait", {
        method: "POST",
      });
      renderPlayerProfile(data.player_profile);
    } catch (error) {
      return;
    } finally {
      stopProgress();
      button.disabled = false;
      button.textContent = originalLabel;
    }
  }

  async function uploadPlayerPortrait(file) {
    if (!file) {
      return;
    }
    const button = elements.playerUploadPortraitButton;
    button.disabled = true;
    const originalLabel = button.textContent;
    button.textContent = "Uploading...";
    try {
      const data = await request("/api/player-profile/portrait/upload", {
        method: "POST",
        headers: { "Content-Type": file.type || "application/octet-stream" },
        body: file,
      });
      renderPlayerProfile(data.player_profile);
    } catch (error) {
      return;
    } finally {
      button.disabled = false;
      button.textContent = originalLabel;
    }
  }

  async function removePlayerPortrait() {
    try {
      const data = await request("/api/player-profile/portrait", {
        method: "DELETE",
      });
      renderPlayerProfile(data.player_profile);
    } catch (error) {
      return;
    }
  }

  function renderCharacters() {
    elements.characterList.replaceChildren();
    if (state.characters.length === 0) {
      const empty = document.createElement("li");
      empty.className = "character-empty";
      empty.textContent = "No characters yet.";
      elements.characterList.append(empty);
      return;
    }

    for (const character of state.characters) {
      const item = document.createElement("li");
      item.className = "character-item";

      const name = document.createElement("h4");
      name.textContent = character.name;
      item.append(name);

      const portraitRow = document.createElement("div");
      portraitRow.className = "character-portrait-row";
      const url = portraitUrl(character.reference_image_path);
      if (url) {
        const portrait = document.createElement("img");
        portrait.className = "character-portrait";
        portrait.src = url;
        portrait.alt = `${character.name} portrait`;
        portrait.loading = "lazy";
        portrait.addEventListener("click", () => openLightbox(url, ""));
        portraitRow.append(portrait);
      }

      const portraitActions = document.createElement("div");
      portraitActions.className = "character-portrait-actions";
      const generatePortraitButton = document.createElement("button");
      generatePortraitButton.className = "button button-secondary character-generate-portrait-button";
      generatePortraitButton.type = "button";
      generatePortraitButton.textContent = "Generate portrait";
      generatePortraitButton.addEventListener("click", () =>
        generateCharacterPortrait(character, generatePortraitButton),
      );
      const uploadPortraitButton = document.createElement("button");
      uploadPortraitButton.className = "button button-secondary character-upload-portrait-button";
      uploadPortraitButton.type = "button";
      uploadPortraitButton.textContent = "Upload photo";
      const fileInput = document.createElement("input");
      fileInput.type = "file";
      fileInput.accept = "image/png,image/jpeg,image/webp";
      fileInput.hidden = true;
      fileInput.addEventListener("change", () => {
        const file = fileInput.files && fileInput.files[0];
        fileInput.value = "";
        if (file) {
          uploadCharacterPortrait(character, file, uploadPortraitButton);
        }
      });
      uploadPortraitButton.addEventListener("click", () => fileInput.click());
      portraitActions.append(generatePortraitButton, uploadPortraitButton, fileInput);
      if (url) {
        const removePortraitButton = document.createElement("button");
        removePortraitButton.className = "button button-danger character-remove-portrait-button";
        removePortraitButton.type = "button";
        removePortraitButton.textContent = "Remove";
        removePortraitButton.addEventListener("click", () =>
          removeCharacterPortrait(character),
        );
        portraitActions.append(removePortraitButton);
      }
      portraitRow.append(portraitActions);
      item.append(portraitRow);

      if (character.appearance) {
        const appearance = document.createElement("p");
        appearance.className = "character-appearance";
        appearance.textContent = character.appearance;
        item.append(appearance);
      }
      if (character.notes) {
        const notes = document.createElement("p");
        notes.className = "character-notes";
        notes.textContent = character.notes;
        item.append(notes);
      }

      const actions = document.createElement("div");
      actions.className = "character-actions";
      const edit = document.createElement("button");
      edit.className = "button button-secondary character-edit-button";
      edit.type = "button";
      edit.textContent = "Edit";
      edit.addEventListener("click", () => editCharacter(character));
      const remove = document.createElement("button");
      remove.className = "button button-danger character-delete-button";
      remove.type = "button";
      remove.textContent = "Delete";
      remove.addEventListener("click", () => deleteCharacter(character));
      actions.append(edit, remove);
      item.append(actions);
      elements.characterList.append(item);
    }
  }

  async function refreshCharacters() {
    if (!state.story) {
      return;
    }
    try {
      const data = await request(
        `/api/stories/${state.story.id}/characters`,
      );
      state.characters = data.characters;
      renderCharacters();
    } catch (error) {
      return;
    }
  }

  function editCharacter(character) {
    state.editingCharacterId = character.id;
    elements.characterNameInput.value = character.name;
    elements.characterDescriptionInput.value = character.notes || "";
    elements.characterAppearanceInput.value = character.appearance || "";
    elements.saveCharacterButton.textContent = "Save character";
    elements.cancelCharacterButton.hidden = false;
    elements.characterNameInput.focus();
  }

  async function deleteCharacter(character) {
    if (!state.story || !confirm("Delete this character?")) {
      return;
    }
    try {
      await request(
        `/api/stories/${state.story.id}/characters/${character.id}`,
        { method: "DELETE" },
      );
      if (state.editingCharacterId === character.id) {
        resetCharacterForm();
      }
      await refreshCharacters();
    } catch (error) {
      return;
    }
  }

  async function autoUpdateMemory() {
    if (!state.story) {
      return;
    }

    elements.autoMemoryButton.disabled = true;
    elements.autoMemoryButton.textContent = "Updating...";
    try {
      const data = await request(
        `/api/stories/${state.story.id}/auto-memory`,
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({}),
        },
      );
      state.story = data.story;
      state.characters = data.characters;
      elements.editStoryMemory.value = data.story.story_memory || "";
      renderStoryBible();
      renderCharacters();
      await refreshStories();
      elements.storyMemoryStatus.textContent = "Updated from story";
    } catch (error) {
      return;
    } finally {
      elements.autoMemoryButton.disabled = false;
      elements.autoMemoryButton.textContent = "Auto-update from story";
    }
  }

  const STORY_STRUCTURE_LABELS = {
    freeform: "Freeform",
    three_act: "Three-Act",
    kishotenketsu: "Kishōtenketsu",
  };

  const DEFAULT_ACTS_BY_STRUCTURE = {
    freeform: [],
    three_act: [
      { key: "setup", name: "Setup", goal: "Establish the protagonist, world, and central stakes." },
      { key: "confrontation", name: "Confrontation", goal: "Escalate the central conflict through obstacles and choices." },
      { key: "resolution", name: "Resolution", goal: "Resolve the conflict and show the consequences." },
    ],
    kishotenketsu: [
      { key: "ki", name: "Ki", goal: "Introduce the setting, characters, and ordinary situation." },
      { key: "sho", name: "Sho", goal: "Develop the established situation and details." },
      { key: "ten", name: "Ten", goal: "Introduce a surprising turn that reframes the situation." },
      { key: "ketsu", name: "Ketsu", goal: "Bring the elements together into a new understanding." },
    ],
  };

  function currentStoryBible() {
    const raw = state.story && state.story.story_bible;
    if (raw && typeof raw === "object") {
      return {
        premise: raw.premise || "",
        structure_mode: raw.structure_mode || "freeform",
        acts: Array.isArray(raw.acts) ? raw.acts : [],
        current_act: raw.current_act || null,
        world_rules: Array.isArray(raw.world_rules) ? raw.world_rules : [],
      };
    }
    return {
      premise: "",
      structure_mode: "freeform",
      acts: [],
      current_act: null,
      world_rules: [],
    };
  }

  function setStoryBibleTab(tabName) {
    if (!elements.storyBibleSection || !elements.memoryCastSection) {
      return;
    }
    const showBible = tabName !== "memory";
    elements.storyBibleSection.hidden = !showBible;
    elements.memoryCastSection.hidden = showBible;
    if (elements.tabStoryBible) {
      elements.tabStoryBible.classList.toggle("is-active", showBible);
      elements.tabStoryBible.setAttribute("aria-selected", String(showBible));
    }
    if (elements.tabMemoryCast) {
      elements.tabMemoryCast.classList.toggle("is-active", !showBible);
      elements.tabMemoryCast.setAttribute("aria-selected", String(!showBible));
    }
  }

  function addWorldRuleRow(text = "", hardConstraint = true) {
    if (!elements.storyBibleRulesList) {
      return;
    }
    const row = document.createElement("div");
    row.className = "world-rule-row";

    const input = document.createElement("input");
    input.type = "text";
    input.className = "world-rule-text";
    input.placeholder = "e.g. Magic requires spoken ink, no resurrection...";
    input.value = text;

    const controls = document.createElement("div");
    controls.className = "world-rule-controls";

    const hardLabel = document.createElement("label");
    hardLabel.className = "world-rule-hard-label";
    const hardCheckbox = document.createElement("input");
    hardCheckbox.type = "checkbox";
    hardCheckbox.className = "world-rule-hard";
    hardCheckbox.checked = Boolean(hardConstraint);
    const hardText = document.createElement("span");
    hardText.textContent = "Hard rule";
    hardLabel.append(hardCheckbox, hardText);

    const removeButton = document.createElement("button");
    removeButton.type = "button";
    removeButton.className = "button button-secondary world-rule-remove";
    removeButton.textContent = "Remove";
    removeButton.addEventListener("click", () => row.remove());

    controls.append(hardLabel, removeButton);
    row.append(input, controls);
    elements.storyBibleRulesList.append(row);
  }

  function renderStoryBibleActInputs(mode, existingActs) {
    if (!elements.storyBibleActInputs) {
      return;
    }
    elements.storyBibleActInputs.replaceChildren();
    if (mode === "freeform") {
      return;
    }
    const acts =
      Array.isArray(existingActs) && existingActs.length > 0
        ? existingActs
        : DEFAULT_ACTS_BY_STRUCTURE[mode] || [];
    for (const act of acts) {
      const wrap = document.createElement("div");
      wrap.className = "story-act-input-row";
      wrap.dataset.actKey = act.key;
      wrap.dataset.actName = act.name;

      const label = document.createElement("label");
      label.textContent = `${act.name} goal`;
      const textarea = document.createElement("textarea");
      textarea.className = "story-act-goal-input";
      textarea.rows = 2;
      textarea.value = act.goal || "";
      label.append(textarea);
      wrap.append(label);
      elements.storyBibleActInputs.append(wrap);
    }
  }

  function renderStoryBible() {
    if (!elements.storyBibleSection) {
      return;
    }
    const bible = currentStoryBible();
    if (elements.storyBibleModeBadge) {
      elements.storyBibleModeBadge.textContent =
        STORY_STRUCTURE_LABELS[bible.structure_mode] || bible.structure_mode;
    }
    if (elements.storyBibleActList) {
      elements.storyBibleActList.replaceChildren();
      if (!bible.acts.length) {
        const empty = document.createElement("li");
        empty.className = "story-act-empty";
        empty.textContent = "Freeform story — no act structure set yet.";
        elements.storyBibleActList.append(empty);
      } else {
        for (const act of bible.acts) {
          const item = document.createElement("li");
          const isCurrent = act.key === bible.current_act;
          item.className = isCurrent ? "story-act-item is-current" : "story-act-item";

          const titleRow = document.createElement("div");
          titleRow.className = "story-act-title-row";
          const nameEl = document.createElement("strong");
          nameEl.textContent = act.name;
          titleRow.append(nameEl);
          if (isCurrent) {
            const badge = document.createElement("span");
            badge.className = "story-act-current-badge";
            badge.textContent = "Current";
            titleRow.append(badge);
          }

          const goalEl = document.createElement("p");
          goalEl.className = "story-act-goal";
          goalEl.textContent = act.goal;

          item.append(titleRow, goalEl);
          elements.storyBibleActList.append(item);
        }
      }
    }
    if (elements.storyBibleStructure) {
      elements.storyBibleStructure.value = bible.structure_mode;
    }
    renderStoryBibleActInputs(bible.structure_mode, bible.acts);
    if (elements.storyBibleRulesList) {
      elements.storyBibleRulesList.replaceChildren();
      for (const rule of bible.world_rules) {
        addWorldRuleRow(rule.text || "", rule.hard_constraint !== false);
      }
    }
  }

  async function saveStoryBible(event) {
    event.preventDefault();
    if (!state.story) {
      return;
    }
    const mode = elements.storyBibleStructure
      ? elements.storyBibleStructure.value
      : "freeform";
    const acts = [];
    if (mode !== "freeform" && elements.storyBibleActInputs) {
      for (const row of elements.storyBibleActInputs.querySelectorAll(
        ".story-act-input-row",
      )) {
        const goal = row.querySelector(".story-act-goal-input")?.value.trim() || "";
        if (row.dataset.actKey && row.dataset.actName && goal) {
          acts.push({
            key: row.dataset.actKey,
            name: row.dataset.actName,
            goal,
          });
        }
      }
    }
    const worldRules = [];
    if (elements.storyBibleRulesList) {
      for (const row of elements.storyBibleRulesList.querySelectorAll(".world-rule-row")) {
        const text = row.querySelector(".world-rule-text")?.value.trim() || "";
        if (!text) {
          continue;
        }
        const hard = Boolean(row.querySelector(".world-rule-hard")?.checked);
        worldRules.push({ text, hard_constraint: hard });
      }
    }
    const payload = {
      structure_mode: mode,
      world_rules: worldRules,
    };
    if (mode !== "freeform" && acts.length > 0) {
      payload.acts = acts;
    }
    const targetStoryId = state.story.id;
    try {
      const data = await request(`/api/stories/${targetStoryId}/story-bible`, {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      if (!state.story || state.story.id !== targetStoryId) {
        await refreshStories();
        return;
      }
      state.story = data.story;
      renderStoryBible();
      await refreshStories();
      if (elements.storyBibleStatus) {
        elements.storyBibleStatus.textContent = "Saved";
        window.setTimeout(() => {
          elements.storyBibleStatus.textContent = "";
        }, 3000);
      }
    } catch (error) {
      return;
    }
  }

  async function generateStoryBible() {
    if (!state.story || !elements.generateStoryBibleButton) {
      return;
    }
    const targetStoryId = state.story.id;
    const button = elements.generateStoryBibleButton;
    button.disabled = true;
    button.textContent = "Generating...";
    const body = {};
    const selectedMode = elements.storyBibleStructure
      ? elements.storyBibleStructure.value
      : "";
    if (selectedMode && selectedMode !== "freeform") {
      body.structure_mode = selectedMode;
    }
    try {
      const data = await request(
        `/api/stories/${targetStoryId}/story-bible/generate`,
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(body),
        },
      );
      if (!state.story || state.story.id !== targetStoryId) {
        await refreshStories();
        return;
      }
      state.story = data.story;
      renderStoryBible();
      await refreshStories();
      if (elements.storyBibleStatus) {
        elements.storyBibleStatus.textContent = "Generated";
        window.setTimeout(() => {
          elements.storyBibleStatus.textContent = "";
        }, 3000);
      }
    } catch (error) {
      return;
    } finally {
      button.disabled = false;
      button.textContent = "Generate Story Bible";
    }
  }

  async function saveStoryMemory(event) {
    if (event && typeof event.preventDefault === "function") {
      event.preventDefault();
    }
    if (!state.story) {
      return;
    }
    const targetStoryId = state.story.id;
    try {
      const payload = {
        setup_prompt: elements.editSetupPrompt.value,
        story_memory: elements.editStoryMemory.value,
        visual_style: elements.editVisualStyle.value,
      };
      if (elements.editArtEngine) {
        payload.image_engine = elements.editArtEngine.value;
      }
      if (elements.editModelSelect) {
        payload.model = elements.editModelSelect.value;
      }
      const data = await request(`/api/stories/${targetStoryId}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      if (!state.story || state.story.id !== targetStoryId) {
        await refreshStories();
        return;
      }
      state.story = data.story;
      elements.storyMemoryStatus.textContent = "Saved";
      await refreshStories();
      window.setTimeout(() => {
        elements.storyMemoryStatus.textContent = "";
      }, 3000);
    } catch (error) {
      return;
    }
  }

  async function saveCharacter(event) {
    event.preventDefault();
    if (!state.story) {
      return;
    }
    const name = elements.characterNameInput.value;
    if (!name.trim()) {
      return;
    }
    const body = {
      name,
      notes: elements.characterDescriptionInput.value,
      appearance: elements.characterAppearanceInput.value,
    };
    try {
      if (state.editingCharacterId !== null) {
        await request(
          `/api/stories/${state.story.id}/characters/${state.editingCharacterId}`,
          {
            method: "PATCH",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(body),
          },
        );
      } else {
        await request(`/api/stories/${state.story.id}/characters`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(body),
        });
      }
      resetCharacterForm();
      await refreshCharacters();
    } catch (error) {
      return;
    }
  }

  async function sendMessage(event) {
    event.preventDefault();
    if (!state.story || state.sending || !elements.messageInput.value.trim()) {
      return;
    }

    const draft = elements.messageInput.value;
    const content = draft;
    state.editingMessageId = null;
    state.sending = true;
    setComposerEnabled(true);

    const userBubble = document.createElement("article");
    userBubble.className = "message user";
    const userHeader = document.createElement("div");
    userHeader.className = "message-header";
    const userRole = document.createElement("span");
    userRole.textContent = "You";
    userHeader.append(userRole);
    const userContent = document.createElement("p");
    userContent.className = "message-content";
    userContent.textContent = content;
    userBubble.append(userHeader, userContent);

    const assistantBubble = document.createElement("article");
    assistantBubble.className = "message assistant";
    const assistantHeader = document.createElement("div");
    assistantHeader.className = "message-header";
    const assistantRole = document.createElement("span");
    assistantRole.textContent = "Assistant";
    assistantHeader.append(assistantRole);
    const assistantContent = document.createElement("p");
    assistantContent.className = "message-content";
    assistantContent.textContent = "Writing...";
    assistantBubble.append(assistantHeader, assistantContent);

    elements.transcript.append(userBubble, assistantBubble);
    scrollTranscriptToBottom();
    elements.messageInput.value = "";
    clearError();

    try {
      let response;
      try {
        response = await fetch(`/api/stories/${state.story.id}/messages/stream`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            content,
            reply_length: selectedReplyLength(),
          }),
        });
      } catch (error) {
        showError("Unable to reach the server. Check your connection and try again.");
        elements.messageInput.value = draft;
        userBubble.remove();
        assistantBubble.remove();
        return;
      }

      if (!response.ok) {
        let data = {};
        try {
          data = await response.json();
        } catch (error) {
          data = {};
        }
        const detail =
          typeof data.detail === "string" ? data.detail : "Request failed.";
        showError(detail);
        elements.messageInput.value = draft;
        userBubble.remove();
        assistantBubble.remove();
        return;
      }

      clearError();
      if (!response.body || typeof response.body.getReader !== "function") {
        throw new Error("This browser cannot read streaming responses.");
      }

      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";
      let firstDelta = true;
      let terminal = false;

      function handleEvent(block) {
        const normalized = block.replace(/\r\n/g, "\n");
        let eventName = "";
        const dataLines = [];
        for (const line of normalized.split("\n")) {
          if (line.startsWith("event:")) {
            eventName = line.slice("event:".length).trim();
          } else if (line.startsWith("data:")) {
            dataLines.push(line.slice("data:".length).replace(/^ /, ""));
          }
        }
        if (!eventName || dataLines.length === 0) {
          return;
        }

        let data;
        try {
          data = JSON.parse(dataLines.join("\n"));
        } catch (error) {
          showError("Received an invalid reply from the server.");
          terminal = true;
          return;
        }

        if (eventName === "delta") {
          if (typeof data.content === "string" && data.content) {
            if (firstDelta) {
              assistantContent.textContent = data.content;
              firstDelta = false;
            } else {
              assistantContent.textContent += data.content;
            }
            scrollTranscriptToBottom();
          }
        } else if (eventName === "done") {
          terminal = true;
          state.sending = false;
          state.story = data.story;
          state.messages.push(data.user_message, data.assistant_message);
          userBubble.remove();
          assistantBubble.remove();
          elements.messageInput.value = "";
          renderStoryBible();
          renderMessages();
          refreshStories();
        } else if (eventName === "error") {
          terminal = true;
          const detail =
            typeof data.detail === "string"
              ? data.detail
              : "The reply could not be completed.";
          showError(detail);
          elements.messageInput.value = draft;
          userBubble.remove();
          assistantBubble.remove();
        }
      }

      while (true) {
        const { value, done } = await reader.read();
        if (done) {
          break;
        }
        buffer += decoder.decode(value, { stream: true });
        buffer = buffer.replace(/\r\n/g, "\n");

        let separatorIndex = buffer.indexOf("\n\n");
        while (separatorIndex !== -1) {
          const block = buffer.slice(0, separatorIndex);
          buffer = buffer.slice(separatorIndex + 2);
          handleEvent(block);
          separatorIndex = buffer.indexOf("\n\n");
        }
      }

      buffer += decoder.decode();
      buffer = buffer.replace(/\r\n/g, "\n");
      if (buffer.trim()) {
        handleEvent(buffer);
      }

      if (!terminal) {
        showError("The reply ended without a complete response.");
        elements.messageInput.value = draft;
        userBubble.remove();
        assistantBubble.remove();
      }
    } catch (error) {
      showError(
        typeof error.message === "string" && error.message
          ? error.message
          : "Unable to stream a reply. Please try again.",
      );
      elements.messageInput.value = draft;
      userBubble.remove();
      assistantBubble.remove();
    } finally {
      state.sending = false;
      setComposerEnabled(Boolean(state.story));
    }
  }

  async function updateServerStatus() {
    const endpoint = elements.statusText.dataset.healthEndpoint || "/api/health";
    try {
      const data = await request(endpoint);
      if (data.status !== "ok") {
        throw new Error("Server returned an unexpected status.");
      }
      elements.statusDot.className = "status-dot ok";
      elements.statusText.textContent = `${data.app} v${data.version} is running`;
    } catch (error) {
      elements.statusDot.className = "status-dot bad";
      elements.statusText.textContent = "Server unreachable";
    }
  }

  function syncSidebarFormLayout() {
    const formOpen = Boolean(
      (elements.newStoryForm && !elements.newStoryForm.hidden) ||
      (elements.playerProfilePanel && !elements.playerProfilePanel.hidden) ||
      (elements.imageLabPanel && !elements.imageLabPanel.hidden),
    );
    const bibleOpen = Boolean(
      elements.storyDetailsPanel && !elements.storyDetailsPanel.hidden,
    );
    const editingPost = state.editingMessageId !== null;
    if (elements.appShell) {
      elements.appShell.classList.toggle("sidebar-form-open", formOpen);
      elements.appShell.classList.toggle("story-bible-open", bibleOpen);
      elements.appShell.classList.toggle("editing-message", editingPost);
    }
  }

  if (elements.playerProfileButton && elements.playerProfilePanel) {
    elements.playerProfileButton.addEventListener("click", () => {
      const opening = elements.playerProfilePanel.hidden;
      elements.playerProfilePanel.hidden = !opening;
      elements.playerProfileButton.setAttribute("aria-expanded", String(opening));
      if (opening) {
        elements.newStoryForm.hidden = true;
        if (elements.imageLabPanel) {
          elements.imageLabPanel.hidden = true;
          elements.imageLabButton.setAttribute("aria-expanded", "false");
        }
        setChatHeadingHidden(false);
        elements.playerProfileStatus.textContent = "";
        loadPlayerProfile();
      }
      syncSidebarFormLayout();
    });
  }
  if (elements.closePlayerProfileButton && elements.playerProfilePanel) {
    elements.closePlayerProfileButton.addEventListener("click", () => {
      elements.playerProfilePanel.hidden = true;
      elements.playerProfileButton.setAttribute("aria-expanded", "false");
      syncSidebarFormLayout();
    });
  }
  if (elements.imageLabButton && elements.imageLabPanel) {
    elements.imageLabButton.addEventListener("click", openImageLab);
  }
  if (elements.imageLabCloseButton && elements.imageLabPanel) {
    elements.imageLabCloseButton.addEventListener("click", () => {
      elements.imageLabPanel.hidden = true;
      elements.imageLabButton.setAttribute("aria-expanded", "false");
      syncSidebarFormLayout();
    });
  }
  if (elements.imageLabEngineSelect) {
    elements.imageLabEngineSelect.addEventListener(
      "change",
      applyImageLabEngineDefaults,
    );
  }
  if (elements.imageLabReferenceInput) {
    elements.imageLabReferenceInput.addEventListener("change", () =>
      uploadImageLabReferences(),
    );
  }
  if (elements.imageLabGenerateButton) {
    elements.imageLabGenerateButton.addEventListener(
      "click",
      generateImageLabImage,
    );
  }
  if (elements.imageLabResultImage) {
    elements.imageLabResultImage.addEventListener("click", () => {
      if (elements.imageLabResultImage.src) {
        openLightbox(elements.imageLabResultImage.src, "");
      }
    });
  }
  if (elements.playerProfileForm) {
    elements.playerProfileForm.addEventListener("submit", savePlayerProfile);
  }
  if (elements.playerGeneratePortraitButton) {
    elements.playerGeneratePortraitButton.addEventListener("click", generatePlayerPortrait);
  }
  if (elements.playerUploadPortraitButton && elements.playerPortraitFileInput) {
    elements.playerUploadPortraitButton.addEventListener("click", () =>
      elements.playerPortraitFileInput.click(),
    );
    elements.playerPortraitFileInput.addEventListener("change", () => {
      const file =
        elements.playerPortraitFileInput.files &&
        elements.playerPortraitFileInput.files[0];
      elements.playerPortraitFileInput.value = "";
      if (file) {
        uploadPlayerPortrait(file);
      }
    });
  }
  if (elements.playerRemovePortraitButton) {
    elements.playerRemovePortraitButton.addEventListener("click", removePlayerPortrait);
  }
  if (elements.playerProfilePortrait) {
    elements.playerProfilePortrait.addEventListener("click", () => {
      if (elements.playerProfilePortrait.src) {
        openLightbox(elements.playerProfilePortrait.src, "");
      }
    });
  }

  elements.newStoryButton.addEventListener("click", () => {
    elements.newStoryForm.hidden = !elements.newStoryForm.hidden;
    if (!elements.newStoryForm.hidden) {
      setChatHeadingHidden(false);
      if (elements.playerProfilePanel) {
        elements.playerProfilePanel.hidden = true;
        if (elements.playerProfileButton) {
          elements.playerProfileButton.setAttribute("aria-expanded", "false");
        }
      }
      if (elements.imageLabPanel) {
        elements.imageLabPanel.hidden = true;
        if (elements.imageLabButton) {
          elements.imageLabButton.setAttribute("aria-expanded", "false");
        }
      }
      // Keep the top chrome (banner + Stories) visible while creating a story.
      formSessionDefaultStyle = elements.styleSelect.value;
      resetInitialCharacters();
      if (elements.modelSelect.value === "" && state.preferredModel) {
        elements.modelSelect.value = state.preferredModel;
      }
      elements.titleInput.focus();
    }
    syncSidebarFormLayout();
  });
  elements.surpriseConceptButton.addEventListener("click", () => {
    createSurpriseStory(elements.surpriseConceptButton);
  });
  elements.surpriseConceptInput.addEventListener("keydown", (event) => {
    if (event.key === "Enter") {
      event.preventDefault();
      elements.surpriseConceptButton.click();
    }
  });
  elements.cancelNewStoryButton.addEventListener("click", () => {
    resetInitialCharacters();
    elements.newStoryForm.hidden = true;
    syncSidebarFormLayout();
  });
  if (elements.tabStoryBible) {
    elements.tabStoryBible.addEventListener("click", () => setStoryBibleTab("bible"));
  }
  if (elements.tabMemoryCast) {
    elements.tabMemoryCast.addEventListener("click", () => setStoryBibleTab("memory"));
  }
  if (elements.storyBibleStructure) {
    elements.storyBibleStructure.addEventListener("change", () => {
      const mode = elements.storyBibleStructure.value;
      const bible = currentStoryBible();
      renderStoryBibleActInputs(
        mode,
        mode === bible.structure_mode ? bible.acts : [],
      );
    });
  }
  if (elements.addWorldRuleButton) {
    elements.addWorldRuleButton.addEventListener("click", () => addWorldRuleRow("", true));
  }
  if (elements.storyBibleForm) {
    elements.storyBibleForm.addEventListener("submit", saveStoryBible);
  }
  if (elements.generateStoryBibleButton) {
    elements.generateStoryBibleButton.addEventListener("click", generateStoryBible);
  }
  elements.storyDetailsButton.addEventListener("click", () => {
    if (!state.story) {
      return;
    }
    elements.storyDetailsPanel.hidden = !elements.storyDetailsPanel.hidden;
    elements.storyDetailsButton.setAttribute(
      "aria-expanded",
      String(!elements.storyDetailsPanel.hidden),
    );
    if (!elements.storyDetailsPanel.hidden) {
      elements.editSetupPrompt.value = state.story.setup_prompt || "";
      elements.editStoryMemory.value = state.story.story_memory || "";
      elements.editVisualStyle.value =
        state.story.visual_style || "photorealistic";
      if (elements.editArtEngine) {
        elements.editArtEngine.value = state.story.image_engine || "";
      }
      if (elements.editModelSelect) {
        syncStoryModelSelect(state.story.model || "");
      }
      elements.storyMemoryStatus.textContent = "";
      if (elements.storyBibleStatus) {
        elements.storyBibleStatus.textContent = "";
      }
      renderStoryBible();
      renderCharacters();
    }
    syncSidebarFormLayout();
  });
  elements.newStoryForm.addEventListener("submit", createStory);
  elements.addInitialCharacterButton.addEventListener(
    "click",
    addInitialCharacterRow,
  );
  elements.storyMemoryForm.addEventListener("submit", saveStoryMemory);
  if (elements.editVisualStyle) {
    elements.editVisualStyle.addEventListener("change", () => saveStoryMemory());
  }
  if (elements.editArtEngine) {
    elements.editArtEngine.addEventListener("change", () => saveStoryMemory());
  }
  if (elements.editModelSelect) {
    elements.editModelSelect.addEventListener("change", () => saveStoryMemory());
  }
  elements.autoMemoryButton.addEventListener("click", autoUpdateMemory);
  elements.characterForm.addEventListener("submit", saveCharacter);
  elements.cancelCharacterButton.addEventListener("click", resetCharacterForm);
  elements.deleteStoryButton.addEventListener("click", deleteStory);
  elements.composerForm.addEventListener("submit", sendMessage);
  elements.lightboxCloseButton.addEventListener("click", closeLightbox);
  elements.imageLightbox.addEventListener("click", (event) => {
    if (event.target === elements.imageLightbox) {
      closeLightbox();
    }
  });
  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape" && !elements.imageLightbox.hidden) {
      closeLightbox();
    }
  });

  function setChatHeadingHidden(hidden) {
    let shouldHide = hidden;
    if (!elements.storyDetailsPanel.hidden || !elements.newStoryForm.hidden) {
      shouldHide = false;
    }
    const wasHidden = Boolean(
      elements.chatHeading && elements.chatHeading.classList.contains("is-hidden"),
    );
    if (elements.chatHeading) {
      elements.chatHeading.classList.toggle("is-hidden", shouldHide);
    }
    // On phones the same scroll gesture also tucks away the top banner and
    // the Stories strip (CSS scopes this to max-width: 799px).
    if (elements.appShell) {
      elements.appShell.classList.toggle("chrome-hidden", shouldHide);
    }
    if (wasHidden !== shouldHide) {
      // Ignore layout-driven scrollTop clamping while the 180ms header
      // transition resizes the transcript viewport.
      headingToggleLockUntil = Date.now() + 280;
    }
  }

  function scrollTranscriptToBottom() {
    // Jump instantly: the CSS smooth scroll would animate downward and
    // look like the user scrolling down, hiding the Memory & Cast bar.
    const previousBehavior = elements.transcript.style.scrollBehavior;
    elements.transcript.style.scrollBehavior = "auto";
    elements.transcript.scrollTop = elements.transcript.scrollHeight;
    elements.transcript.style.scrollBehavior = previousBehavior;
    lastTranscriptScrollTop = Math.max(0, elements.transcript.scrollTop);
    lastTranscriptClientHeight = elements.transcript.clientHeight;
  }

  function revealChatHeading() {
    setChatHeadingHidden(false);
    lastTranscriptScrollTop = Math.max(0, elements.transcript.scrollTop);
    lastTranscriptClientHeight = elements.transcript.clientHeight;
  }

  function isHeadingTransitionScroll(clientHeight) {
    return (
      Date.now() < headingToggleLockUntil ||
      (lastTranscriptClientHeight > 0 && clientHeight !== lastTranscriptClientHeight)
    );
  }

  elements.transcript.addEventListener(
    "scroll",
    () => {
      const currentTop = Math.max(0, elements.transcript.scrollTop);
      const clientHeight = elements.transcript.clientHeight;
      const maxScroll = elements.transcript.scrollHeight - clientHeight;
      const delta = currentTop - lastTranscriptScrollTop;
      if (!elements.storyDetailsPanel.hidden) {
        setChatHeadingHidden(false);
      } else if (!isHeadingTransitionScroll(clientHeight)) {
        if (currentTop <= 12) {
          setChatHeadingHidden(false);
        } else if (delta > 6 && currentTop > 48 && maxScroll > 120) {
          setChatHeadingHidden(true);
        } else if (delta < -6) {
          setChatHeadingHidden(false);
        }
      }
      lastTranscriptScrollTop = currentTop;
      lastTranscriptClientHeight = clientHeight;
    },
    { passive: true },
  );

  elements.storyDetailsButton.addEventListener("click", () => {
    revealChatHeading();
  });

  function updateAppHeight() {
    const height = window.visualViewport
      ? window.visualViewport.height
      : window.innerHeight;
    document.documentElement.style.setProperty(
      "--app-height",
      `${height}px`,
    );
  }

  updateAppHeight();
  window.addEventListener("resize", updateAppHeight);
  window.addEventListener("orientationchange", updateAppHeight);
  if (window.visualViewport) {
    window.visualViewport.addEventListener("resize", updateAppHeight);
    window.visualViewport.addEventListener("scroll", updateAppHeight);
  }
  elements.messageInput.addEventListener("focus", () => {
    window.setTimeout(() => {
      updateAppHeight();
      elements.composerForm.scrollIntoView({ block: "end" });
      scrollTranscriptToBottom();
    }, 300);
  });

  setComposerEnabled(false);
  renderStoryList();
  refreshStories();
  loadModels();
  loadArtEngineInfo();
  updateServerStatus();
})();

