import { FormEvent, useMemo, useState } from "react";
import { useNavigate } from "react-router-dom";
import { useAuth } from "../auth/AuthContext";

interface PwRule {
  label: string;
  test: (pw: string) => boolean;
}

const PASSWORD_RULES: PwRule[] = [
  { label: "At least 8 characters", test: (pw) => pw.length >= 8 },
  { label: "One uppercase letter", test: (pw) => /[A-Z]/.test(pw) },
  { label: "One lowercase letter", test: (pw) => /[a-z]/.test(pw) },
  { label: "One number", test: (pw) => /\d/.test(pw) },
  {
    label: "One special character",
    test: (pw) => /[^A-Za-z0-9]/.test(pw),
  },
];

export function ChangePasswordPage() {
  const { user, changePassword, isAuthenticated } = useAuth();
  const navigate = useNavigate();
  const [currentPw, setCurrentPw] = useState("");
  const [newPw, setNewPw] = useState("");
  const [confirmPw, setConfirmPw] = useState("");
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);

  const ruleResults = useMemo(
    () => PASSWORD_RULES.map((r) => ({ ...r, pass: r.test(newPw) })),
    [newPw]
  );
  const allRulesPass = ruleResults.every((r) => r.pass);
  const matchesConfirm = newPw.length > 0 && newPw === confirmPw;

  if (!isAuthenticated || !user) {
    navigate("/login", { replace: true });
    return null;
  }

  const handleSubmit = async (e: FormEvent) => {
    e.preventDefault();
    setError("");

    if (!allRulesPass) {
      setError("Please meet all password requirements");
      return;
    }
    if (!matchesConfirm) {
      setError("Passwords do not match");
      return;
    }

    setLoading(true);
    try {
      await changePassword(currentPw, newPw);
      navigate(user.role === "admin" ? "/admin" : "/");
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : "Password change failed");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="auth-page">
      <div className="auth-card">
        <h1 className="auth-card__title">Change Password</h1>
        {user.must_reset_pw && (
          <p className="auth-card__subtitle">
            You must change your temporary password before continuing.
          </p>
        )}
        <form onSubmit={handleSubmit} className="auth-form">
          <label className="auth-form__label">
            Current Password
            <input
              type="password"
              className="auth-form__input"
              value={currentPw}
              onChange={(e) => setCurrentPw(e.target.value)}
              required
              autoFocus
            />
          </label>
          <label className="auth-form__label">
            New Password
            <input
              type="password"
              className="auth-form__input"
              value={newPw}
              onChange={(e) => setNewPw(e.target.value)}
              required
            />
          </label>

          {newPw.length > 0 && (
            <ul className="pw-rules">
              {ruleResults.map((r) => (
                <li
                  key={r.label}
                  className={r.pass ? "pw-rules__item--pass" : "pw-rules__item--fail"}
                >
                  {r.pass ? "\u2713" : "\u2717"} {r.label}
                </li>
              ))}
            </ul>
          )}

          <label className="auth-form__label">
            Confirm New Password
            <input
              type="password"
              className="auth-form__input"
              value={confirmPw}
              onChange={(e) => setConfirmPw(e.target.value)}
              required
            />
          </label>

          {confirmPw.length > 0 && (
            <p className={matchesConfirm ? "pw-match--pass" : "pw-match--fail"}>
              {matchesConfirm ? "\u2713 Passwords match" : "\u2717 Passwords do not match"}
            </p>
          )}

          {error && <p className="auth-form__error">{error}</p>}
          <button
            type="submit"
            className="auth-form__button"
            disabled={loading || !allRulesPass || !matchesConfirm}
          >
            {loading ? "Changing..." : "Change Password"}
          </button>
        </form>
      </div>
    </div>
  );
}
