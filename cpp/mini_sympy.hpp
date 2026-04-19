/**
 * @file mini_sympy.hpp
 * @brief A lightweight symbolic engine for multivariate polynomials.
 * * This header implements basic symbolic manipulation (addition, multiplication, 
 * and differentiation) for polynomials with 4 variables, typically used for 
 * quaternion-based optimization in PnP problems. It uses GMP (mpq_class) 
 * to ensure coefficients remain exact rationals, avoiding floating-point drift.
 */

#pragma once
#include <vector>
#include <sstream>
#include <gmpxx.h>

using namespace std;

/**
 * @struct Term
 * @brief Represents a single monomial term: c * (q0^e0 * q1^e1 * q2^e2 * q3^e3).
 */
struct Term {
    int e[4];    // Array of exponents for the variables q0, q1, q2, q3
    mpq_class c; // Exact rational coefficient (Numerator/Denominator)
    
    /**
     * @brief Checks if two terms have the same signature (exponents).
     * Used for combining like terms during addition.
     */
    bool operator==(const Term& o) const {
        return e[0]==o.e[0] && e[1]==o.e[1] && e[2]==o.e[2] && e[3]==o.e[3];
    }
};

/**
 * @class Poly
 * @brief Manages a collection of Terms to represent a multivariate polynomial.
 */
class Poly {
public:
    vector<Term> terms; // List of monomials making up the polynomial

    Poly() {}

    /**
     * @brief Constructor for a single monomial.
     * @param c The rational coefficient.
     * @param e0..e3 Exponents for each of the 4 variables.
     */
    Poly(mpq_class c, int e0, int e1, int e2, int e3) {
        if (c != 0) terms.push_back({{e0, e1, e2, e3}, c});
    }
    
    /**
     * @brief Internal helper to add another polynomial to this one.
     * Performs "combining like terms" by comparing exponent arrays.
     */
    void add(const Poly& o) {
        for(const auto& t : o.terms) {
            bool found = false;
            for(auto& my_t : terms) {
                if(my_t == t) { 
                    my_t.c += t.c; // Add coefficients of identical monomials
                    found = true; 
                    break; 
                }
            }
            if(!found) terms.push_back(t);
        }
        // Cleanup: remove terms where the coefficient has become zero
        vector<Term> clean;
        for(const auto& t : terms) if(t.c != 0) clean.push_back(t);
        terms = clean;
    }
    
    // --- Operator Overloads for Symbolic Algebra ---

    Poly operator+(const Poly& o) const { Poly res = *this; res.add(o); return res; }
    
    Poly operator-(const Poly& o) const {
        Poly res = *this;
        for(auto t : o.terms) { 
            t.c = -t.c; 
            Poly temp; temp.terms.push_back(t); 
            res.add(temp); 
        }
        return res;
    }

    /**
     * @brief Polynomial Multiplication (FOIL method / Distributive property).
     * Complexity: O(N * M) where N and M are the number of terms in each polynomial.
     */
    Poly operator*(const Poly& o) const {
        Poly res;
        for(const auto& t1 : terms) {
            for(const auto& t2 : o.terms) {
                // (c1 * var^e1) * (c2 * var^e2) = (c1*c2) * var^(e1+e2)
                Poly temp(t1.c * t2.c, 
                          t1.e[0]+t2.e[0], t1.e[1]+t2.e[1], 
                          t1.e[2]+t2.e[2], t1.e[3]+t2.e[3]);
                res.add(temp);
            }
        }
        return res;
    }
    
    /**
     * @brief Partial Differentiation with respect to a variable index (0-3).
     * Implements the power rule: d/dx(c * x^n) = (c*n) * x^(n-1).
     * @param var Index of the variable to differentiate by (q0=0, q1=1, etc.)
     */
    Poly diff(int var) const {
        Poly res;
        for(const auto& t : terms) {
            if(t.e[var] > 0) {
                // New coefficient is c * old_exponent
                Poly temp(t.c * mpq_class(t.e[var]), 
                          t.e[0] - (var==0), t.e[1] - (var==1), 
                          t.e[2] - (var==2), t.e[3] - (var==3));
                res.add(temp);
            }
        }
        return res;
    }
    
    /**
     * @brief Formats the polynomial as a string compatible with msolve input.
     * Example: "3/4*q0^2*q1^1 + 1/2*q2^1"
     */
    string to_msolve_string() const {
        if(terms.empty()) return "0";
        stringstream ss;
        for(size_t i=0; i<terms.size(); ++i) {
            if(i > 0 && terms[i].c > 0) ss << "+"; // Leading '+' for positive terms (except first)
            
            ss << terms[i].c.get_str(); // Get rational as string "num/den"
            
            if(terms[i].e[0]>0) ss << "*q0^" << terms[i].e[0];
            if(terms[i].e[1]>0) ss << "*q1^" << terms[i].e[1];
            if(terms[i].e[2]>0) ss << "*q2^" << terms[i].e[2];
            if(terms[i].e[3]>0) ss << "*q3^" << terms[i].e[3];
        }
        return ss.str();
    }
};
