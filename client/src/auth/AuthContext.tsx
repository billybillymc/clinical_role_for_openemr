import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useState,
} from "react";
import type { ReactNode } from "react";

interface User {
  role: "admin" | "provider";
  email: string;
  display_name: string;
  must_reset_pw: boolean;
}

interface AuthState {
  user: User | null;
  accessToken: string | null;
  refreshToken: string | null;
}

interface AuthContextValue {
  user: User | null;
  accessToken: string | null;
  isAuthenticated: boolean;
  login: (email: string, password: string) => Promise<User>;
  logout: () => void;
  changePassword: (currentPw: string, newPw: string) => Promise<void>;
  clearMustResetFlag: () => void;
}

const AuthContext = createContext<AuthContextValue | null>(null);

const BASE_URL =
  (import.meta as unknown as { env: { VITE_API_BASE_URL?: string } }).env
    .VITE_API_BASE_URL ?? "/api/v1";

export function AuthProvider({ children }: { children: ReactNode }) {
  const [auth, setAuth] = useState<AuthState>(() => {
    // Restore from sessionStorage on mount
    const stored = sessionStorage.getItem("auth");
    if (stored) {
      try {
        return JSON.parse(stored);
      } catch {
        // ignore
      }
    }
    return { user: null, accessToken: null, refreshToken: null };
  });

  // Persist to sessionStorage when auth changes
  useEffect(() => {
    if (auth.user) {
      sessionStorage.setItem("auth", JSON.stringify(auth));
    } else {
      sessionStorage.removeItem("auth");
    }
  }, [auth]);

  const login = useCallback(async (email: string, password: string): Promise<User> => {
    const res = await fetch(`${BASE_URL}/auth/login`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ email, password }),
    });
    if (!res.ok) {
      const body = await res.json().catch(() => ({}));
      throw new Error(body.detail || "Login failed");
    }
    const data = await res.json();
    const user: User = {
      role: data.role,
      email,
      display_name: data.display_name,
      must_reset_pw: data.must_reset_pw,
    };
    setAuth({
      user,
      accessToken: data.access_token,
      refreshToken: data.refresh_token,
    });
    return user;
  }, []);

  const logout = useCallback(() => {
    setAuth({ user: null, accessToken: null, refreshToken: null });
  }, []);

  const changePassword = useCallback(
    async (currentPw: string, newPw: string) => {
      const res = await fetch(`${BASE_URL}/auth/change-password`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Authorization: `Bearer ${auth.accessToken}`,
        },
        body: JSON.stringify({
          current_password: currentPw,
          new_password: newPw,
        }),
      });
      if (!res.ok) {
        const body = await res.json().catch(() => ({}));
        throw new Error(body.detail || "Password change failed");
      }
      // Clear the must_reset_pw flag
      setAuth((prev) => ({
        ...prev,
        user: prev.user ? { ...prev.user, must_reset_pw: false } : null,
      }));
    },
    [auth.accessToken]
  );

  const clearMustResetFlag = useCallback(() => {
    setAuth((prev) => ({
      ...prev,
      user: prev.user ? { ...prev.user, must_reset_pw: false } : null,
    }));
  }, []);

  const value = useMemo<AuthContextValue>(
    () => ({
      user: auth.user,
      accessToken: auth.accessToken,
      isAuthenticated: !!auth.user,
      login,
      logout,
      changePassword,
      clearMustResetFlag,
    }),
    [auth, login, logout, changePassword, clearMustResetFlag]
  );

  return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>;
}

export function useAuth(): AuthContextValue {
  const ctx = useContext(AuthContext);
  if (!ctx) throw new Error("useAuth must be used within AuthProvider");
  return ctx;
}
