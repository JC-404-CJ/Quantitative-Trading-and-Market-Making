#include <iostream>
#include <fstream>
#include <sstream>
#include <vector>
#include <string>
#include <cmath>
#include <memory>
#include <algorithm>
#include <stdexcept>
#include <iomanip>
#include <cctype>

using namespace std;

const string INPUT_FILE  = <the path to the input CSV file>;
const string OUTPUT_FILE = <the path to the output CSV file>;


// ----------------------------- Parsing helpers -----------------------------
static string clean(string s) {
    if (s.size() >= 3 && (unsigned char)s[0] == 0xEF
        && (unsigned char)s[1] == 0xBB && (unsigned char)s[2] == 0xBF)
        s = s.substr(3);
    while (!s.empty() && isspace((unsigned char)s.front())) s.erase(s.begin());
    while (!s.empty() && isspace((unsigned char)s.back()))  s.pop_back();
    if (s.size() >= 2 && s.front() == '"' && s.back() == '"') s = s.substr(1, s.size() - 2);
    return s;
}

static int    toInt(const string& s)    { return stoi(clean(s)); }
static double toDouble(const string& s) { return stod(clean(s)); }

static double tenorToDays(const string& raw) {
    string s = clean(raw);
    if (s.size() < 2) throw runtime_error("Bad tenor: " + raw);
    char unit = s.back();
    int  n    = stoi(s.substr(0, s.size() - 1));
    switch (unit) {
        case 'D': case 'd': return n;
        case 'W': case 'w': return n * 7;
        case 'M':           return n * 30;
        case 'Y': case 'y': return n * 360;
        default: throw runtime_error("Unknown tenor unit: " + raw);
    }
}

static int freqToDays(const string& raw) {
    string s = clean(raw);
    if (s.empty() || (s.back() != 'm' && s.back() != 'M'))
        throw runtime_error("Bad freq: " + raw);
    return stoi(s.substr(0, s.size() - 1)) * 30;
}

static vector<vector<string>> readCSV(const string& path) {
    ifstream f(path);
    if (!f) throw runtime_error("Cannot open " + path);
    vector<vector<string>> rows;
    string line;
    while (getline(f, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        vector<string> row;
        stringstream ss(line);
        string cell;
        while (getline(ss, cell, ',')) row.push_back(cell);
        rows.push_back(std::move(row));
    }
    return rows;
}


// ----------------------------- Interpolation -----------------------------
class Interpolator {
public:
    virtual ~Interpolator() = default;
    virtual double value(const vector<double>& xs, const vector<double>& ys, double x) const = 0;
    virtual vector<double> weights(const vector<double>& xs, double x) const = 0;
    virtual string name() const = 0;
};

static size_t findSegment(const vector<double>& xs, double x) {
    if (x < xs.front() - 1e-9 || x > xs.back() + 1e-9)
        throw runtime_error("Interp: x out of range");
    for (size_t i = 0; i + 1 < xs.size(); ++i)
        if (xs[i] <= x && x <= xs[i + 1]) return i;
    return xs.size() - 2;
}

class LinearInterp : public Interpolator {
public:
    double value(const vector<double>& xs, const vector<double>& ys, double x) const override {
        size_t i = findSegment(xs, x);
        double a = (xs[i + 1] - x) / (xs[i + 1] - xs[i]);
        return a * ys[i] + (1.0 - a) * ys[i + 1];
    }
    vector<double> weights(const vector<double>& xs, double x) const override {
        vector<double> w(xs.size(), 0.0);
        size_t i = findSegment(xs, x);
        double a = (xs[i + 1] - x) / (xs[i + 1] - xs[i]);
        w[i] = a; w[i + 1] = 1.0 - a;
        return w;
    }
    string name() const override { return "Linear"; }
};

class AvgQuadraticInterp : public Interpolator {
    static void lagrange3(double x0, double x1, double x2, double x,
                          double& l0, double& l1, double& l2) {
        l0 = (x - x1) * (x - x2) / ((x0 - x1) * (x0 - x2));
        l1 = (x - x0) * (x - x2) / ((x1 - x0) * (x1 - x2));
        l2 = (x - x0) * (x - x1) / ((x2 - x0) * (x2 - x1));
    }
public:
    double value(const vector<double>& xs, const vector<double>& ys, double x) const override {
        auto w = weights(xs, x);
        double y = 0.0;
        for (size_t k = 0; k < xs.size(); ++k) y += w[k] * ys[k];
        return y;
    }
    vector<double> weights(const vector<double>& xs, double x) const override {
        size_t n = xs.size();
        vector<double> w(n, 0.0);
        size_t i = findSegment(xs, x);
        // First segment: linear (per spec).
        if (n < 3 || i == 0) {
            double a = (xs[i + 1] - x) / (xs[i + 1] - xs[i]);
            w[i] = a; w[i + 1] = 1.0 - a;
            return w;
        }
        // Last segment: only the left quadratic is available — use it directly.
        if (i + 2 >= n) {
            double l0, l1, l2;
            lagrange3(xs[i - 1], xs[i], xs[i + 1], x, l0, l1, l2);
            w[i - 1] = l0; w[i] = l1; w[i + 1] = l2;
            return w;
        }
        // Middle segment: linear average of left and right quadratics.
        double a = (xs[i + 1] - x) / (xs[i + 1] - xs[i]);
        double lL0, lL1, lL2, lR0, lR1, lR2;
        lagrange3(xs[i - 1], xs[i],     xs[i + 1], x, lL0, lL1, lL2);
        lagrange3(xs[i],     xs[i + 1], xs[i + 2], x, lR0, lR1, lR2);
        w[i - 1] += a       * lL0;
        w[i]     += a       * lL1 + (1.0 - a) * lR0;
        w[i + 1] += a       * lL2 + (1.0 - a) * lR1;
        w[i + 2] +=                 (1.0 - a) * lR2;
        return w;
    }
    string name() const override { return "AvgQuadratic"; }
};


// ----------------------------- Discount Curve -----------------------------
class DiscountCurve {
    vector<double>          days_;     // node maturities (days)
    vector<double>          logDF_;    // ln(DF) at nodes
    shared_ptr<Interpolator> interp_;
public:
    DiscountCurve(vector<double> days, vector<double> logDFs, shared_ptr<Interpolator> interp)
        : days_(std::move(days)), logDF_(std::move(logDFs)), interp_(std::move(interp)) {}

    double logDF(double t)  const { return t <= 0.0 ? 0.0 : interp_->value(days_, logDF_, t); }
    double DF(double t)     const { return exp(logDF(t)); }
    vector<double> nodeWeights(double t) const {
        return t <= 0.0 ? vector<double>(days_.size(), 0.0) : interp_->weights(days_, t);
    }
    const vector<double>&   days()   const { return days_; }
    const vector<double>&   logDFs() const { return logDF_; }
    shared_ptr<Interpolator> interpolator() const { return interp_; }
};


// ----------------------------- Swap product -----------------------------
struct Swap {
    double notional;
    double fixedRatePct;
    double maturityDays;
    int    fixedFreqDays;
    int    floatFreqDays;   // Not needed: float leg PV telescopes to N(1 - DF(T)).
};

static vector<double> paymentDates(double maturity, int freqDays) {
    vector<double> dates;
    int n = (int)round(maturity / (double)freqDays);
    if (n == 0) { dates.push_back(maturity); return dates; }
    for (int k = 1; k <= n; ++k) dates.push_back(double(k) * freqDays);
    dates.back() = maturity;
    return dates;
}

// PV to the fixed-rate payer: receive float - pay fixed.
static double swapPV(const Swap& s, const DiscountCurve& c) {
    double pvFloat = s.notional * (1.0 - c.DF(s.maturityDays));
    double annuity = 0.0, prev = 0.0;
    for (double T : paymentDates(s.maturityDays, s.fixedFreqDays)) {
        annuity += (T - prev) / 360.0 * c.DF(T);
        prev = T;
    }
    return pvFloat - s.notional * s.fixedRatePct / 100.0 * annuity;
}

static double parRate(const Swap& s, const DiscountCurve& c) {
    double annuity = 0.0, prev = 0.0;
    for (double T : paymentDates(s.maturityDays, s.fixedFreqDays)) {
        annuity += (T - prev) / 360.0 * c.DF(T);
        prev = T;
    }
    return 100.0 * (1.0 - c.DF(s.maturityDays)) / annuity;
}


// ----------------------------- Curve builders -----------------------------
static DiscountCurve buildCashCurve(const vector<double>& T, const vector<double>& ratesPct,
                                    shared_ptr<Interpolator> interp) {
    vector<double> logDF(T.size());
    for (size_t i = 0; i < T.size(); ++i)
        logDF[i] = -log(1.0 + ratesPct[i] / 100.0 * T[i] / 360.0);
    return DiscountCurve(T, logDF, interp);
}

// Swap-calibration cashflow schedule. For maturity <= 6M, a single exchange.
static vector<double> swapCalibSchedule(double maturity) {
    if (maturity <= 180.0 + 1e-9) return {maturity};
    return paymentDates(maturity, 180);
}

// Bootstrap the swap discount curve node-by-node via Newton.
// At each node k the par-swap equation is:
//   1 - exp(x_k) = q_k * sum_j DCF_j * exp(y_j),  y_j interpolated from x_0..x_k.
static DiscountCurve buildSwapCurve(const vector<double>& T, const vector<double>& parPct,
                                    shared_ptr<Interpolator> interp) {
    size_t n = T.size();
    vector<double> logDF(n);
    for (size_t k = 0; k < n; ++k) {
        double Tk = T[k];
        double q  = parPct[k] / 100.0;
        if (Tk <= 180.0 + 1e-9) {
            logDF[k] = -log(1.0 + q * Tk / 360.0);
            continue;
        }
        auto dates = swapCalibSchedule(Tk);
        vector<double> partialT(T.begin(),     T.begin()     + k + 1);
        vector<double> partialX(logDF.begin(), logDF.begin() + k + 1);
        double x = logDF[k - 1] * (Tk / T[k - 1]);   // flat-rate extrapolation as warm start
        for (int iter = 0; iter < 200; ++iter) {
            partialX[k] = x;
            DiscountCurve partial(partialT, partialX, interp);
            double annuity = 0.0, dAnnuity = 0.0, prev = 0.0;
            for (double Tj : dates) {
                double DCFj = (Tj - prev) / 360.0;
                double DFj  = exp(partial.logDF(Tj));
                auto   wj   = partial.nodeWeights(Tj);
                annuity  += DCFj * DFj;
                dAnnuity += DCFj * DFj * wj[k];
                prev = Tj;
            }
            double DFTk = exp(x);
            double R    = 1.0 - DFTk - q * annuity;
            double dR   = -DFTk - q * dAnnuity;
            double dx   = -R / dR;
            x += dx;
            if (fabs(dx) < 1e-14 && fabs(R) < 1e-14) break;
        }
        logDF[k] = x;
    }
    return DiscountCurve(T, logDF, interp);
}


// ----------------------------- Analytical Risk -----------------------------
// Gradient of fixed-payer PV with respect to each node's log-DF, on the full curve.
static vector<double> dPV_dx(const Swap& s, const DiscountCurve& c) {
    size_t n = c.days().size();
    vector<double> g(n, 0.0);
    double DFT = c.DF(s.maturityDays);
    auto   wT  = c.nodeWeights(s.maturityDays);
    for (size_t k = 0; k < n; ++k) g[k] += -s.notional * DFT * wT[k];

    double prev = 0.0;
    for (double Tj : paymentDates(s.maturityDays, s.fixedFreqDays)) {
        double DCFj = (Tj - prev) / 360.0;
        double DFj  = c.DF(Tj);
        auto   wj   = c.nodeWeights(Tj);
        double coef = -s.notional * s.fixedRatePct / 100.0 * DCFj * DFj;
        for (size_t k = 0; k < n; ++k) g[k] += coef * wj[k];
        prev = Tj;
    }
    return g;
}

// Cash-curve risk: cash quotes are independent so the Jacobian is diagonal.
//   x_k = -ln(1 + r_k/100 * T_k/360)  =>  dx_k/dr_k = -T_k/36000 * DF_k.
static vector<double> cashRisk(const Swap& s, const DiscountCurve& c, const vector<double>& T) {
    size_t n = T.size();
    auto g = dPV_dx(s, c);
    vector<double> risk(n);
    for (size_t k = 0; k < n; ++k) {
        double DFk = exp(c.logDFs()[k]);
        double dxk = -T[k] * DFk / 36000.0;
        risk[k] = g[k] * dxk;
    }
    return risk;
}

// Swap-curve risk: bootstrap couples x_k to (x_0..x_{k-1}, q_k). Propagate via
// implicit-function theorem to get J[k][j] = dx_k / dq_j, then chain with dPV/dx.
static vector<double> swapRisk(const Swap& s, const DiscountCurve& c,
                               const vector<double>& T, const vector<double>& parPct,
                               shared_ptr<Interpolator> interp) {
    size_t n = T.size();
    vector<vector<double>> J(n, vector<double>(n, 0.0));
    for (size_t k = 0; k < n; ++k) {
        double Tk = T[k];
        double q  = parPct[k] / 100.0;
        if (Tk <= 180.0 + 1e-9) {
            double DFk = exp(c.logDFs()[k]);
            J[k][k] = -Tk * DFk / 36000.0;
            continue;
        }
        vector<double> partialT(T.begin(),            T.begin()            + k + 1);
        vector<double> partialX(c.logDFs().begin(),   c.logDFs().begin()   + k + 1);
        DiscountCurve partial(partialT, partialX, interp);

        auto   dates = swapCalibSchedule(Tk);
        vector<double> sumW(k + 1, 0.0);
        double annuity = 0.0, prev = 0.0;
        for (double Tj : dates) {
            double DCFj = (Tj - prev) / 360.0;
            double DFj  = exp(partial.logDF(Tj));
            auto   wj   = partial.nodeWeights(Tj);
            for (size_t i = 0; i <= k; ++i) sumW[i] += DCFj * DFj * wj[i];
            annuity += DCFj * DFj;
            prev = Tj;
        }
        double DFTk  = exp(partialX[k]);
        double dGdxk = -DFTk - q * sumW[k];
        for (size_t j = 0; j <= k; ++j) {
            double rhs = (j == k) ? -annuity / 100.0 : 0.0;
            for (size_t i = 0; i < k; ++i) rhs += -q * sumW[i] * J[i][j];
            J[k][j] = -rhs / dGdxk;
        }
    }
    auto g = dPV_dx(s, c);
    vector<double> risk(n, 0.0);
    for (size_t j = 0; j < n; ++j)
        for (size_t k = 0; k < n; ++k) risk[j] += g[k] * J[k][j];
    return risk;
}


// ----------------------------- Main -----------------------------
int main() {
    auto rows = readCSV(INPUT_FILE);
    int  nQuotes = toInt(rows[0][0]);

    vector<double> T(nQuotes), cashPct(nQuotes), swapPct(nQuotes);
    for (int i = 0; i < nQuotes; ++i) {
        T[i]       = tenorToDays(rows[1 + i][0]);
        cashPct[i] = toDouble(rows[1 + i][1]);
        swapPct[i] = toDouble(rows[1 + i][2]);
    }

    double tQ1 = toDouble(rows[1 + nQuotes][0]);

    Swap newSwap;
    newSwap.notional      = 100.0;
    newSwap.fixedRatePct  = toDouble(rows[2 + nQuotes][0]);
    newSwap.maturityDays  = tenorToDays(rows[2 + nQuotes][1]);
    newSwap.fixedFreqDays = freqToDays(rows[2 + nQuotes][2]);
    newSwap.floatFreqDays = freqToDays(rows[2 + nQuotes][3]);

    auto linear  = make_shared<LinearInterp>();
    auto avgQuad = make_shared<AvgQuadraticInterp>();

    DiscountCurve cashLin = buildCashCurve(T, cashPct, linear);
    DiscountCurve cashAQ  = buildCashCurve(T, cashPct, avgQuad);
    DiscountCurve swapLin = buildSwapCurve(T, swapPct, linear);
    DiscountCurve swapAQ  = buildSwapCurve(T, swapPct, avgQuad);

    double q1[4] = { cashLin.DF(tQ1), cashAQ.DF(tQ1), swapLin.DF(tQ1), swapAQ.DF(tQ1) };

    double pv[4] = {
        swapPV(newSwap, cashLin), swapPV(newSwap, cashAQ),
        swapPV(newSwap, swapLin), swapPV(newSwap, swapAQ)
    };
    double pr[4] = {
        parRate(newSwap, cashLin), parRate(newSwap, cashAQ),
        parRate(newSwap, swapLin), parRate(newSwap, swapAQ)
    };

    auto rCashLin = cashRisk(newSwap, cashLin, T);
    auto rCashAQ  = cashRisk(newSwap, cashAQ,  T);
    auto rSwapLin = swapRisk(newSwap, swapLin, T, swapPct, linear);
    auto rSwapAQ  = swapRisk(newSwap, swapAQ,  T, swapPct, avgQuad);

    ofstream out(OUTPUT_FILE);
    if (!out) throw runtime_error("Cannot write " + OUTPUT_FILE);
    out << fixed << setprecision(10);
    out << q1[0] << "," << q1[1] << "," << q1[2] << "," << q1[3] << "\n";
    out << pv[0] << "," << pv[1] << "," << pv[2] << "," << pv[3] << "\n";
    out << pr[0] << "," << pr[1] << "," << pr[2] << "," << pr[3] << "\n";
    for (int i = 0; i < nQuotes; ++i)
        out << rCashLin[i] << "," << rCashAQ[i]  << ","
            << rSwapLin[i] << "," << rSwapAQ[i]  << "\n";

    cout << " Output written to " << OUTPUT_FILE << "\n";
    return 0;
}
