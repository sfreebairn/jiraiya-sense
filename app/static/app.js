"use strict";

(() => {
  const elements = {
    storyList: document.getElementById("story-list"),
    newStoryButton: document.getElementById("new-story-button"),
    newStoryForm: document.getElementById("new-story-form"),
    titleInput: document.getElementById("story-title-input"),
    setupInput: document.getElementById("setup-prompt-input"),
    styleSelect: document.getElementById("visual-style-select"),
    modelSelect: document.getElementById("model-select"),
    cancelNewStoryButton: document.getElementById("cancel-new-story-button"),
    deleteStoryButton: document.getElementById("delete-story-button"),
    emptyState: document.getElementById("empty-state"),
    chatView: document.getElementById("chat-view"),
    activeStoryTitle: document.getElementById("active-story-title"),
    transcript: document.getElementById("chat-transcript"),
    composerForm: document.getElementById("composer-form"),
    messageInput: document.getElementById("message-input"),
    sendButton: document.getElementById("send-button"),
    errorBanner: document.getElementById("error-banner"),
    statusDot: document.getElementById("status-dot"),
    statusText: document.getElementById("status-text"),
  };

  const state = {
    stories: [],
    story: null,
    messages: [],
    sending: false,
    preferredModel: "",
  };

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
      throw new Error(detail);
    }
    clearError();
    return data;
  }

  function setComposerEnabled(enabled) {
    elements.messageInput.disabled = !enabled || state.sending;
    elements.sendButton.disabled = !enabled || state.sending;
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

  function renderMessages() {
    elements.transcript.replaceChildren();
    for (const message of state.messages) {
      const bubble = document.createElement("article");
      bubble.className = `message ${message.role}`;

      const header = document.createElement("div");
      header.className = "message-header";
      const role = document.createElement("span");
      role.textContent = message.role === "user" ? "You" : "Assistant";
      header.append(role);

      const content = document.createElement("p");
      content.className = "message-content";
      content.textContent = message.content;
      bubble.append(header, content);

      const rollback = document.createElement("button");
      rollback.className = "rollback-button";
      rollback.type = "button";
      rollback.textContent = "Rollback here";
      rollback.addEventListener("click", () => rollbackTo(message.id));
      bubble.append(rollback);
      elements.transcript.append(bubble);
    }
    elements.transcript.scrollTop = elements.transcript.scrollHeight;
  }

  async function openStory(storyId) {
    try {
      const data = await request(`/api/stories/${storyId}`);
      state.story = data.story;
      state.messages = data.messages;
      elements.activeStoryTitle.textContent = data.story.title;
      elements.emptyState.hidden = true;
      elements.chatView.hidden = false;
      setComposerEnabled(true);
      renderMessages();
      renderStoryList();
    } catch (error) {
      return;
    }
  }

  async function loadModels() {
    try {
      const data = await request("/api/models");
      const defaultOption = document.createElement("option");
      defaultOption.value = "";
      defaultOption.textContent = "Default model";
      elements.modelSelect.replaceChildren(defaultOption);
      for (const model of data.models) {
        const option = document.createElement("option");
        option.value = model;
        option.textContent = model;
        elements.modelSelect.append(option);
      }
      if (data.models.includes(data.default_model)) {
        state.preferredModel = data.default_model;
      } else if (data.models.length > 0) {
        state.preferredModel = data.models[0];
      } else {
        state.preferredModel = "";
      }
      elements.modelSelect.value = state.preferredModel;
    } catch (error) {
      elements.modelSelect.replaceChildren();
      const defaultOption = document.createElement("option");
      defaultOption.value = "";
      defaultOption.textContent = "Default model";
      elements.modelSelect.append(defaultOption);
    }
  }

  async function createStory(event) {
    event.preventDefault();
    const body = {
      title: elements.titleInput.value,
      setup_prompt: elements.setupInput.value,
      visual_style: elements.styleSelect.value,
    };
    if (elements.modelSelect.value) {
      body.model = elements.modelSelect.value;
    }
    try {
      const data = await request("/api/stories", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      elements.newStoryForm.reset();
      elements.modelSelect.value = state.preferredModel;
      elements.newStoryForm.hidden = true;
      await refreshStories();
      await openStory(data.story.id);
    } catch (error) {
      return;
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
      elements.chatView.hidden = true;
      elements.emptyState.hidden = false;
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
      elements.activeStoryTitle.textContent = data.story.title;
      renderMessages();
      await refreshStories();
    } catch (error) {
      return;
    }
  }

  async function sendMessage(event) {
    event.preventDefault();
    if (!state.story || state.sending || !elements.messageInput.value.trim()) {
      return;
    }

    const content = elements.messageInput.value;
    state.sending = true;
    setComposerEnabled(true);
    const loading = document.createElement("div");
    loading.className = "message loading";
    loading.textContent = "Writing...";
    elements.transcript.append(loading);
    elements.transcript.scrollTop = elements.transcript.scrollHeight;

    try {
      const data = await request(`/api/stories/${state.story.id}/messages`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ content }),
      });
      elements.messageInput.value = "";
      state.story = data.story;
      state.messages.push(data.user_message, data.assistant_message);
      renderMessages();
      await refreshStories();
    } catch (error) {
      return;
    } finally {
      loading.remove();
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

  elements.newStoryButton.addEventListener("click", () => {
    elements.newStoryForm.hidden = !elements.newStoryForm.hidden;
    if (!elements.newStoryForm.hidden) {
      if (elements.modelSelect.value === "" && state.preferredModel) {
        elements.modelSelect.value = state.preferredModel;
      }
      elements.titleInput.focus();
    }
  });
  elements.cancelNewStoryButton.addEventListener("click", () => {
    elements.newStoryForm.hidden = true;
  });
  elements.newStoryForm.addEventListener("submit", createStory);
  elements.deleteStoryButton.addEventListener("click", deleteStory);
  elements.composerForm.addEventListener("submit", sendMessage);

  setComposerEnabled(false);
  renderStoryList();
  refreshStories();
  loadModels();
  updateServerStatus();
})();
