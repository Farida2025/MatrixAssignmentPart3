import java.util.Arrays;

public class MatrixAssignmentPart3 {

    public static double[][] invertLU(double[][] A) {
        int n = A.length;
        double[][] L = new double[n][n];
        double[][] U = new double[n][n];

        for (int i = 0; i < n; i++) {
            for (int k = i; k < n; k++) {
                double sum = 0;
                for (int j = 0; j < i; j++) sum += (L[i][j] * U[j][k]);
                U[i][k] = A[i][k] - sum;
            }
            for (int k = i; k < n; k++) {
                if (i == k) L[i][i] = 1;
                else {
                    double sum = 0;
                    for (int j = 0; j < i; j++) sum += (L[k][j] * U[j][i]);
                    L[k][i] = (A[k][i] - sum) / U[i][i];
                }
            }
        }

        double[][] inv = new double[n][n];
        for (int i = 0; i < n; i++) {
            double[] e = new double[n];
            e[i] = 1.0;
            inv[i] = solveLU(L, U, e);
        }

        return transpose(inv);
    }

    private static double[] solveLU(double[][] L, double[][] U, double[] b) {
        int n = L.length;
        double[] y = new double[n];
        for (int i = 0; i < n; i++) {
            double sum = 0;
            for (int j = 0; j < i; j++) sum += L[i][j] * y[j];
            y[i] = b[i] - sum;
        }
        double[] x = new double[n];
        for (int i = n - 1; i >= 0; i--) {
            double sum = 0;
            for (int j = i + 1; j < n; j++) sum += U[i][j] * x[j];
            x[i] = (y[i] - sum) / U[i][i];
        }
        return x;
    }

    public static double[][] invertIterative(double[][] A, int maxIter) {
        int n = A.length;
        double[][] V = transpose(A);
        double trace = 0;
        for(int i=0; i<n; i++) trace += Math.abs(A[i][i]);
        for(int i=0; i<n; i++)
            for(int j=0; j<n; j++) V[i][j] /= (trace * trace);

        for (int k = 0; k < maxIter; k++) {
            double[][] AV = multiply(A, V);
            double[][] twoI_AV = subtract(identity(n, 2.0), AV);
            V = multiply(V, twoI_AV);
        }
        return V;
    }

    public static void powerMethod(double[][] A, int maxIter, double tol) {
        int n = A.length;
        double[] x = new double[n];
        Arrays.fill(x, 1.0);
        double lambdaOld = 0;

        for (int k = 0; k < maxIter; k++) {
            double[] nextX = multiplyVec(A, x);
            double lambdaNew = nextX[0] / x[0];

            double norm = 0;
            for (double val : nextX) norm += val * val;
            norm = Math.sqrt(norm);
            for (int i = 0; i < n; i++) x[i] = nextX[i] / norm;

            if (Math.abs(lambdaNew - lambdaOld) < tol) {
                System.out.println("Power Method Eigenvalue: " + lambdaNew);
                return;
            }
            lambdaOld = lambdaNew;
        }
    }

    public static void jacobiEigenvalue(double[][] A, int maxIter, double tol) {
        int n = A.length;
        double[][] S = copyMatrix(A);

        for (int k = 0; k < maxIter; k++) {
            int p = 0, q = 1;
            double maxOff = Math.abs(S[0][1]);
            for (int i = 0; i < n; i++) {
                for (int j = i + 1; j < n; j++) {
                    if (Math.abs(S[i][j]) > maxOff) {
                        maxOff = Math.abs(S[i][j]);
                        p = i; q = j;
                    }
                }
            }

            if (maxOff < tol) break;

            double theta = 0.5 * Math.atan2(2 * S[p][q], S[q][q] - S[p][p]);
            double c = Math.cos(theta);
            double s = Math.sin(theta);

            double app = S[p][p], aqq = S[q][q], apq = S[p][q];
            S[p][p] = c*c*app - 2*s*c*apq + s*s*aqq;
            S[q][q] = s*s*app + 2*s*c*apq + c*c*aqq;
            S[p][q] = S[q][p] = 0;

            for (int i = 0; i < n; i++) {
                if (i != p && i != q) {
                    double aip = S[i][p];
                    double aiq = S[i][q];
                    S[i][p] = S[p][i] = c * aip - s * aiq;
                    S[i][q] = S[q][i] = s * aip + c * aiq;
                }
            }
        }

        System.out.print("Jacobi Eigenvalues: ");
        for (int i = 0; i < n; i++) System.out.print(S[i][i] + " ");
        System.out.println();
    }

    private static double[][] multiply(double[][] A, double[][] B) {
        int n = A.length;
        double[][] C = new double[n][n];
        for (int i = 0; i < n; i++)
            for (int j = 0; j < n; j++)
                for (int k = 0; k < n; k++) C[i][j] += A[i][k] * B[k][j];
        return C;
    }

    private static double[] multiplyVec(double[][] A, double[] x) {
        int n = A.length;
        double[] res = new double[n];
        for (int i = 0; i < n; i++)
            for (int j = 0; j < n; j++) res[i] += A[i][j] * x[j];
        return res;
    }

    private static double[][] subtract(double[][] A, double[][] B) {
        int n = A.length;
        double[][] C = new double[n][n];
        for (int i = 0; i < n; i++)
            for (int j = 0; j < n; j++) C[i][j] = A[i][j] - B[i][j];
        return C;
    }

    private static double[][] identity(int n, double scale) {
        double[][] I = new double[n][n];
        for (int i = 0; i < n; i++) I[i][i] = scale;
        return I;
    }

    private static double[][] transpose(double[][] A) {
        int n = A.length;
        double[][] T = new double[n][n];
        for (int i = 0; i < n; i++)
            for (int j = 0; j < n; j++) T[j][i] = A[i][j];
        return T;
    }

    private static double[][] copyMatrix(double[][] A) {
        return Arrays.stream(A).map(double[]::clone).toArray(double[][]::new);
    }

    public static void main(String[] args) {
        double[][] A = {{4, 1}, {1, 3}};

        System.out.println("Inversion (LU)");
        double[][] inv = invertLU(A);
        for(double[] row : inv) System.out.println(Arrays.toString(row));

        System.out.println("\nEigenvalues");
        powerMethod(A, 100, 1e-6);
        jacobiEigenvalue(A, 100, 1e-6);
    }
}