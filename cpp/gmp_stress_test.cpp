#include <iostream>
#include <vector>
#include <chrono>
#include <gmpxx.h>
#include <fstream>
#include <Eigen/Dense>

using namespace std;
using namespace Eigen;

void run_python_coreset(int n) {
    string command = "python3 coreset_bridge.py " + to_string(n) + " > /dev/null 2>&1";
    system(command.c_str());
}

int main() {
    const int MAX_POINTS = 200000;
    const int STEP = 10000; 
    const int D_LIFTED = 91;

    ofstream results("gmp_vs_coreset_cost.csv");
    results << "points,naive_time_ms,coreset_time_ms,naive_digits,coreset_digits,cost_diff" << endl;

    mpq_class naive_total = 0;
    
    // וקטור "פתרון" אקראי קבוע לצורך השוואת ה-Cost
    VectorXd x_test = VectorXd::Random(D_LIFTED);

    cout << "🔥 Starting Dynamic Comparison with Cost Verification..." << endl;

    for (int n = 1; n <= MAX_POINTS; ++n) {
        mpq_class point(1, n + 100);
        
        auto s1 = chrono::high_resolution_clock::now();
        naive_total += point;
        naive_total.canonicalize();
        auto e1 = chrono::high_resolution_clock::now();
        
        if (n % STEP == 0 || n == 1) {
            // הכנת נתונים והרצת קורסט
            MatrixXd L = MatrixXd::Random(n, D_LIFTED);
            FILE* f = fopen("transfer_data.bin", "wb");
            fwrite(L.data(), sizeof(double), n * D_LIFTED, f);
            fclose(f);
            
            run_python_coreset(n);

            ifstream res_f("result_data.bin", ios::binary);
            int num_selected;
            res_f.read((char*)&num_selected, sizeof(int));
            vector<int> indices(num_selected);
            vector<double> weights(num_selected);
            res_f.read((char*)indices.data(), num_selected * sizeof(int));
            res_f.read((char*)weights.data(), num_selected * sizeof(double));
            res_f.close();

            // חישוב Coreset ב-GMP
            mpq_class coreset_total = 0;
            auto s2 = chrono::high_resolution_clock::now();
            for (int i = 0; i < num_selected; ++i) {
                mpq_class w(weights[i]);
                mpq_class val(1, indices[i] + 100);
                coreset_total += w * val;
                coreset_total.canonicalize();
            }
            auto e2 = chrono::high_resolution_clock::now();

            // חישוב הפרש ה-Cost
            // ב-PnP ה-Cost הוא הסכום של ריבועי השגיאות. הקורסט שומר על הסכום הזה.
            mpq_class cost_diff_mpq = naive_total - coreset_total;
            double cost_diff = abs(cost_diff_mpq.get_d());

            double t_naive_ms = chrono::duration_cast<chrono::microseconds>(e1 - s1).count() / 1000.0;
            double t_coreset_ms = chrono::duration_cast<chrono::microseconds>(e2 - s2).count() / 1000.0;

            cout << "Points: " << n << " | Cost Diff: " << cost_diff << endl;
            results << n << "," << t_naive_ms << "," << t_coreset_ms << "," 
                    << naive_total.get_den().get_str().length() << "," 
                    << coreset_total.get_den().get_str().length() << "," << cost_diff << endl;
        }
    }
    results.close();
    return 0;
}