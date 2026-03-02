import { Navigate } from "react-router-dom";
import { useAuth } from "./AuthContext";

interface Props {
  role: "admin" | "provider";
  children: React.ReactNode;
}

export function ProtectedRoute({ role, children }: Props) {
  const { user, isAuthenticated } = useAuth();

  if (!isAuthenticated || !user) {
    return <Navigate to="/login" replace />;
  }

  if (user.must_reset_pw) {
    return <Navigate to="/change-password" replace />;
  }

  if (user.role !== role) {
    // Wrong role — redirect to their home
    return <Navigate to={user.role === "admin" ? "/admin" : "/"} replace />;
  }

  return <>{children}</>;
}
