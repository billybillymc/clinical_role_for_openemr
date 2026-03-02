import { ChatInput } from "../components/ChatInput";
import { ChatWindow } from "../components/ChatWindow";
import { useChat } from "../hooks/useChat";
import { useAuth } from "../auth/AuthContext";

export function ChatPage() {
  const { messages, isLoading, activeToolCalls, sendMessage, clearHistory } =
    useChat();
  const { user, logout } = useAuth();

  return (
    <div className="app">
      <header className="app-header">
        <div className="app-header__left">
          <h1 className="app-header__title">Clinical Role</h1>
          <span className="app-header__subtitle">Provider Portal</span>
        </div>
        <div className="app-header__right">
          <span className="app-header__user">{user?.display_name}</span>
          <button
            className="app-header__clear-btn"
            onClick={clearHistory}
            disabled={isLoading || messages.length === 0}
            title="Clear conversation"
          >
            Clear
          </button>
          <button className="app-header__clear-btn" onClick={logout}>
            Log Out
          </button>
        </div>
      </header>

      <main className="app-main">
        <ChatWindow
          messages={messages}
          isLoading={isLoading}
          activeToolCalls={activeToolCalls}
        />
        <div className="app-input-area">
          <ChatInput onSend={sendMessage} disabled={isLoading} />
          <p className="app-disclaimer">
            AI-assisted draft only. All clinical decisions require physician
            review.
          </p>
        </div>
      </main>
    </div>
  );
}
