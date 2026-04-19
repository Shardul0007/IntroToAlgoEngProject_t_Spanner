#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <sstream>
#include <string>
#include <vector>

using namespace std;

static constexpr double INF = 1e100;

static vector<vector<double>> floyd_warshall(int n, const vector<tuple<int, int, double>>& edges) {
    vector<vector<double>> dist(n, vector<double>(n, INF));
    for (int i = 0; i < n; ++i) {
        dist[i][i] = 0.0;
    }
    for (const auto& e : edges) {
        int u, v;
        double w;
        tie(u, v, w) = e;
        --u;
        --v;
        if (w < dist[u][v]) {
            dist[u][v] = w;
            dist[v][u] = w;
        }
    }

    for (int k = 0; k < n; ++k) {
        for (int i = 0; i < n; ++i) {
            if (dist[i][k] >= INF / 2) {
                continue;
            }
            for (int j = 0; j < n; ++j) {
                double alt = dist[i][k] + dist[k][j];
                if (alt < dist[i][j]) {
                    dist[i][j] = alt;
                }
            }
        }
    }
    return dist;
}

static void print_json_string(const string& key, const string& value, bool trailing_comma = true) {
    cout << '"' << key << "\":\"" << value << '"';
    if (trailing_comma) {
        cout << ',';
    }
}

static void print_json_number(const string& key, double value, bool trailing_comma = true) {
    cout << '"' << key << "\":" << fixed << setprecision(6) << value;
    if (trailing_comma) {
        cout << ',';
    }
}

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    int t;
    if (!(cin >> t)) {
        cerr << "Missing t value\n";
        return 1;
    }

    int n, m;
    cin >> n >> m;
    vector<tuple<int, int, double>> original_edges;
    original_edges.reserve(m);
    for (int i = 0; i < m; ++i) {
        int u, v;
        double w;
        cin >> u >> v >> w;
        original_edges.emplace_back(u, v, w);
    }

    int n2, m2;
    cin >> n2 >> m2;
    if (n != n2) {
        cerr << "Original and spanner vertex counts differ\n";
        return 1;
    }

    vector<tuple<int, int, double>> spanner_edges;
    spanner_edges.reserve(m2);
    for (int i = 0; i < m2; ++i) {
        int u, v;
        double w;
        cin >> u >> v >> w;
        spanner_edges.emplace_back(u, v, w);
    }

    vector<double> extras;
    double x;
    while (cin >> x) {
        extras.push_back(x);
    }

    auto begin = chrono::high_resolution_clock::now();
    auto dist_orig = floyd_warshall(n, original_edges);
    auto dist_span = floyd_warshall(n, spanner_edges);

    int violating_pairs = 0;
    int disconnected_pairs_original = 0;
    int disconnected_pairs_spanner = 0;

    double max_stretch = 1.0;
    double stretch_sum = 0.0;
    long long stretch_count = 0;

    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            if (i == j) {
                continue;
            }

            double d1 = dist_orig[i][j];
            double d2 = dist_span[i][j];

            if (d1 >= INF / 2) {
                disconnected_pairs_original++;
                continue;
            }
            if (d2 >= INF / 2) {
                disconnected_pairs_spanner++;
                violating_pairs++;
                continue;
            }

            double stretch = d2 / d1;
            max_stretch = max(max_stretch, stretch);
            stretch_sum += stretch;
            stretch_count++;

            if (d2 > static_cast<double>(t) * d1 + 1e-9) {
                violating_pairs++;
            }
        }
    }

    double avg_stretch = (stretch_count == 0) ? 1.0 : stretch_sum / static_cast<double>(stretch_count);

    auto end = chrono::high_resolution_clock::now();
    double checker_time_ms = chrono::duration<double, milli>(end - begin).count();

    int phase1_edges = extras.size() > 0 ? static_cast<int>(extras[0]) : -1;
    int phase2_edges = extras.size() > 1 ? static_cast<int>(extras[1]) : -1;
    double phase1_time = extras.size() > 2 ? extras[2] : -1.0;
    double phase2_time = extras.size() > 3 ? extras[3] : -1.0;
    double total_time = extras.size() > 4 ? extras[4] : -1.0;
    int final_cluster_count = extras.size() > 5 ? static_cast<int>(extras[5]) : -1;

    mt19937 rng(static_cast<uint32_t>(chrono::steady_clock::now().time_since_epoch().count()));
    uniform_int_distribution<int> dis(100000, 999999);

    cout << '{';
    print_json_string("status", violating_pairs == 0 ? "YES" : "NO");
    print_json_number("t_value", static_cast<double>(t));
    print_json_number("n_value", static_cast<double>(n));
    print_json_number("original_edges", static_cast<double>(m));
    print_json_number("spanner_edges", static_cast<double>(m2));
    print_json_number("max_stretch", max_stretch);
    print_json_number("avg_stretch", avg_stretch);
    print_json_number("violating_pairs", static_cast<double>(violating_pairs));
    print_json_number("disconnected_pairs_original", static_cast<double>(disconnected_pairs_original));
    print_json_number("disconnected_pairs_spanner", static_cast<double>(disconnected_pairs_spanner));
    print_json_number("phase1_edge_count", static_cast<double>(phase1_edges));
    print_json_number("phase2_edge_count", static_cast<double>(phase2_edges));
    print_json_number("phase1_time", phase1_time);
    print_json_number("phase2_time", phase2_time);
    print_json_number("total_time", total_time);
    print_json_number("final_cluster_count", static_cast<double>(final_cluster_count));
    print_json_number("checker_time_ms", checker_time_ms);
    print_json_number("check", static_cast<double>(dis(rng)), false);
    cout << "}\n";

    return 0;
}