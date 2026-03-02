import { FormEvent, useCallback, useEffect, useState } from "react";
import { useAuth } from "../auth/AuthContext";

interface Provider {
  id: number;
  email: string;
  display_name: string;
  is_active: boolean;
  must_reset_pw: boolean;
  created_at: string;
}

const BASE_URL =
  (import.meta as unknown as { env: { VITE_API_BASE_URL?: string } }).env
    .VITE_API_BASE_URL ?? "/api/v1";

export function AdminDashboard() {
  const { user, accessToken, logout } = useAuth();
  const [providers, setProviders] = useState<Provider[]>([]);
  const [loading, setLoading] = useState(true);
  const [showForm, setShowForm] = useState(false);
  const [formError, setFormError] = useState("");

  // New provider form
  const [newEmail, setNewEmail] = useState("");
  const [newName, setNewName] = useState("");
  const [newTempPw, setNewTempPw] = useState("");

  // Reset password modal
  const [resetTarget, setResetTarget] = useState<Provider | null>(null);
  const [resetPw, setResetPw] = useState("");
  const [resetError, setResetError] = useState("");

  const headers = {
    "Content-Type": "application/json",
    Authorization: `Bearer ${accessToken}`,
  };

  const fetchProviders = useCallback(async () => {
    try {
      const res = await fetch(`${BASE_URL}/admin/providers`, { headers });
      if (res.ok) setProviders(await res.json());
    } finally {
      setLoading(false);
    }
  }, [accessToken]);

  useEffect(() => {
    fetchProviders();
  }, [fetchProviders]);

  const handleCreateProvider = async (e: FormEvent) => {
    e.preventDefault();
    setFormError("");
    try {
      const res = await fetch(`${BASE_URL}/admin/providers`, {
        method: "POST",
        headers,
        body: JSON.stringify({
          email: newEmail,
          display_name: newName,
          temporary_password: newTempPw,
        }),
      });
      if (!res.ok) {
        const body = await res.json().catch(() => ({}));
        throw new Error(body.detail || "Failed to create provider");
      }
      setNewEmail("");
      setNewName("");
      setNewTempPw("");
      setShowForm(false);
      fetchProviders();
    } catch (err: unknown) {
      setFormError(err instanceof Error ? err.message : "Error");
    }
  };

  const toggleActive = async (p: Provider) => {
    await fetch(`${BASE_URL}/admin/providers/${p.id}`, {
      method: "PATCH",
      headers,
      body: JSON.stringify({ is_active: !p.is_active }),
    });
    fetchProviders();
  };

  const handleResetPassword = async (e: FormEvent) => {
    e.preventDefault();
    setResetError("");
    if (!resetTarget) return;
    try {
      const res = await fetch(
        `${BASE_URL}/admin/providers/${resetTarget.id}/reset-password`,
        {
          method: "POST",
          headers,
          body: JSON.stringify({ temporary_password: resetPw }),
        }
      );
      if (!res.ok) {
        const body = await res.json().catch(() => ({}));
        throw new Error(body.detail || "Failed to reset password");
      }
      setResetTarget(null);
      setResetPw("");
      fetchProviders();
    } catch (err: unknown) {
      setResetError(err instanceof Error ? err.message : "Error");
    }
  };

  return (
    <div className="admin-page">
      <header className="app-header">
        <div className="app-header__left">
          <h1 className="app-header__title">Clinical Role</h1>
          <span className="app-header__subtitle">Admin Dashboard</span>
        </div>
        <div className="app-header__right">
          <span className="app-header__user">{user?.display_name}</span>
          <button className="app-header__clear-btn" onClick={logout}>
            Log Out
          </button>
        </div>
      </header>

      <main className="admin-main">
        <section className="admin-guide">
            <h2>Getting Started</h2>
            <ol>
              <li>
                <strong>Register a provider</strong> — Click "Register Provider"
                below and fill in the provider's email, display name, and a
                temporary password (minimum 8 characters).
              </li>
              <li>
                <strong>Share the temporary password</strong> — Give the
                provider their email and temporary password. They will be
                required to set a new password on their first login.
              </li>
              <li>
                <strong>Provider logs in</strong> — The provider signs in at the
                same URL with their email and temporary password, sets a new
                password, and is taken to the clinical chat interface.
              </li>
            </ol>
            <div className="admin-guide__notes">
              <p>
                <strong>After a server restart,</strong> you must log in again
                before providers can use the clinical tools. Your OpenEMR
                credentials are held in memory only and are never saved to disk.
              </p>
              <p>
                You can <strong>disable</strong> a provider's account or{" "}
                <strong>reset their password</strong> at any time from the table
                below.
              </p>
            </div>
          </section>

        <div className="admin-toolbar">
          <h2>Providers</h2>
          <button
            className="auth-form__button"
            onClick={() => setShowForm(!showForm)}
          >
            {showForm ? "Cancel" : "Register Provider"}
          </button>
        </div>

        {showForm && (
          <form onSubmit={handleCreateProvider} className="admin-form">
            <input
              type="email"
              placeholder="Email"
              className="auth-form__input"
              value={newEmail}
              onChange={(e) => setNewEmail(e.target.value)}
              required
            />
            <input
              type="text"
              placeholder="Display name"
              className="auth-form__input"
              value={newName}
              onChange={(e) => setNewName(e.target.value)}
              required
            />
            <input
              type="text"
              placeholder="Temporary password (min 8 chars)"
              className="auth-form__input"
              value={newTempPw}
              onChange={(e) => setNewTempPw(e.target.value)}
              required
              minLength={8}
            />
            {formError && <p className="auth-form__error">{formError}</p>}
            <button type="submit" className="auth-form__button">
              Create
            </button>
          </form>
        )}

        {loading ? (
          <p>Loading...</p>
        ) : providers.length === 0 ? (
          <p className="admin-empty">No providers registered yet.</p>
        ) : (
          <table className="admin-table">
            <thead>
              <tr>
                <th>Name</th>
                <th>Email</th>
                <th>Status</th>
                <th>Password</th>
                <th>Actions</th>
              </tr>
            </thead>
            <tbody>
              {providers.map((p) => (
                <tr key={p.id} className={p.is_active ? "" : "admin-row--inactive"}>
                  <td>{p.display_name}</td>
                  <td>{p.email}</td>
                  <td>{p.is_active ? "Active" : "Disabled"}</td>
                  <td>{p.must_reset_pw ? "Must reset" : "OK"}</td>
                  <td className="admin-actions">
                    <button
                      className="admin-btn"
                      onClick={() => toggleActive(p)}
                    >
                      {p.is_active ? "Disable" : "Enable"}
                    </button>
                    <button
                      className="admin-btn"
                      onClick={() => {
                        setResetTarget(p);
                        setResetPw("");
                        setResetError("");
                      }}
                    >
                      Reset PW
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        )}

        {/* Reset password modal */}
        {resetTarget && (
          <div className="modal-overlay" onClick={() => setResetTarget(null)}>
            <div className="modal-card" onClick={(e) => e.stopPropagation()}>
              <h3>Reset password for {resetTarget.display_name}</h3>
              <form onSubmit={handleResetPassword} className="auth-form">
                <input
                  type="text"
                  placeholder="New temporary password (min 8 chars)"
                  className="auth-form__input"
                  value={resetPw}
                  onChange={(e) => setResetPw(e.target.value)}
                  required
                  minLength={8}
                  autoFocus
                />
                {resetError && (
                  <p className="auth-form__error">{resetError}</p>
                )}
                <div className="modal-actions">
                  <button type="submit" className="auth-form__button">
                    Reset
                  </button>
                  <button
                    type="button"
                    className="admin-btn"
                    onClick={() => setResetTarget(null)}
                  >
                    Cancel
                  </button>
                </div>
              </form>
            </div>
          </div>
        )}
      </main>
    </div>
  );
}
