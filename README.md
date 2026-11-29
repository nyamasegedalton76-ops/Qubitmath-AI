import ast
import os
from google import genai
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
import streamlit as st
import sympy as sp


# ------------------------------------------------------------------
# 0. VISION OCR HELPER (Extracts Math from Camera/Image)
# ------------------------------------------------------------------
def extract_math_from_image(image_file, category, api_key):
    try:
        client = genai.Client(api_key=api_key)
        img = Image.open(image_file)

        prompts = {
            "Calculus & Algebra": (
                "Extract the mathematical expression or equation from this image. "
                "Format it strictly as a single-line Python/SymPy-compatible string "
                "(use ** for exponents, * for multiplication, e.g., 'x**2 - 4 = 0' or 'diff x**3 + 2*x'). "
                "Return ONLY the raw expression string with no markdown, backticks, or explanation."
            ),
            "Matrix Operations": (
                "Extract the matrix from this image. Format it strictly as a Python nested list "
                "(e.g., '[,]'). If there are two matrices, separate them with a semicolon ';'. "
                "Return ONLY the raw list string with no markdown, backticks, or explanation."
            ),
            "Data Analytics": (
                "Extract all numbers/dataset values from this image as a comma-separated list "
                "(e.g., '12, 15, 18, 22'). Return ONLY the numbers with no markdown or explanation."
            ),
        }

        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=[img, prompts[category]],
        )
        return response.text.strip()
    except Exception as e:
        st.error(f"Image Scan Error: {e}")
        return ""


# ------------------------------------------------------------------
# 1. CORE QUBITMATH AI ENGINE (Backend Logic)
# ------------------------------------------------------------------
def solve_math_problem(category, user_input, extra_matrix_input=None):
    try:
        clean_str = user_input.strip().replace("^", "**")
        if not clean_str:
            return {
                "status": "info",
                "message": "Please enter or scan a mathematical expression above.",
            }

        # --- CALCULUS & ALGEBRA ---
        if category == "Calculus & Algebra":
            if "=" in clean_str:
                lhs_str, rhs_str = clean_str.split("=")
                lhs_expr = sp.sympify(lhs_str)
                rhs_expr = sp.sympify(rhs_str)
                equation = sp.Eq(lhs_expr, rhs_expr)
                vars_found = list(equation.free_symbols)

                if not vars_found:
                    return {
                        "status": "error",
                        "message": "No variables found to solve for.",
                    }

                solutions = sp.solve(equation, vars_found)

                steps = [
                    r"\text{Given Equation: } "
                    + sp.latex(lhs_expr)
                    + " = "
                    + sp.latex(rhs_expr),
                    r"\text{Rearranged: } "
                    + sp.latex(lhs_expr - rhs_expr)
                    + " = 0",
                ]

                md_out = (
                    f"### Solution Steps\n\nGiven Equation: ${sp.latex(lhs_expr)} ="
                    f" {sp.latex(rhs_expr)}$\n\nRearranged:"
                    f" ${sp.latex(lhs_expr - rhs_expr)} = 0$\n\n### Final"
                    f" Outputs\n\nSolutions: ${sp.latex(solutions)}$"
                )
                return {
                    "status": "success",
                    "steps": steps,
                    "result_latex": r"\mathbf{Solutions:\ }" + sp.latex(solutions),
                    "plot_expr": lhs_expr - rhs_expr,
                    "markdown_download": md_out,
                }

            lower_input = clean_str.lower()
            is_diff = any(k in lower_input for k in ["derivative", "diff"])
            is_int = any(k in lower_input for k in ["integrate", "int"])

            for kw in ["derivative of", "derivative", "diff", "integrate", "int"]:
                clean_str = clean_str.lower().replace(kw, "").strip()

            expr = sp.sympify(clean_str)
            vars_found = list(expr.free_symbols)
            var = vars_found if vars_found else sp.Symbol("x")

            if is_diff:
                result = sp.diff(expr, var)
                steps = [
                    r"\text{Function: } f("
                    + sp.latex(var)
                    + ") = "
                    + sp.latex(expr),
                    r"\text{Applying differentiation rules with respect to } "
                    + sp.latex(var)
                    + "...",
                ]
                md_out = (
                    f"### Solution Steps\n\nFunction: $f({sp.latex(var)}) ="
                    f" {sp.latex(expr)}$\n\nApplying differentiation"
                    " rules...\n\n### Final"
                    f" Outputs\n\n$\\frac{{df}}{{d{sp.latex(var)}}} ="
                    f" {sp.latex(result)}$"
                )
                return {
                    "status": "success",
                    "steps": steps,
                    "result_latex": (
                        r"\frac{df}{d" + sp.latex(var) + "} = " + sp.latex(result)
                    ),
                    "plot_expr": result,
                    "markdown_download": md_out,
                }

            elif is_int:
                result = sp.integrate(expr, var)
                steps = [
                    r"\text{Integrand: } f("
                    + sp.latex(var)
                    + ") = "
                    + sp.latex(expr),
                    r"\text{Integrating with respect to } "
                    + sp.latex(var)
                    + "...",
                ]
                md_out = (
                    f"### Solution Steps\n\nIntegrand: $f({sp.latex(var)}) ="
                    f" {sp.latex(expr)}$\n\nIntegrating...\n\n### Final"
                    f" Outputs\n\n$\\int f({sp.latex(var)})\\,d{sp.latex(var)} ="
                    f" {sp.latex(result)} + C$"
                )
                return {
                    "status": "success",
                    "steps": steps,
                    "result_latex": (
                        r"\int f("
                        + sp.latex(var)
                        + r")\,d"
                        + sp.latex(var)
                        + " = "
                        + sp.latex(result)
                        + " + C"
                    ),
                    "plot_expr": result,
                    "markdown_download": md_out,
                }

            else:
                result = sp.simplify(expr)
                steps = [
                    r"\text{Original Expression: } " + sp.latex(expr),
                    r"\text{Applying simplification rules...}",
                ]
                md_out = (
                    "### Solution Steps\n\nOriginal Expression:"
                    f" ${sp.latex(expr)}$\n\nSimplifying...\n\n### Final"
                    f" Outputs\n\nSimplified: ${sp.latex(result)}$"
                )
                return {
                    "status": "success",
                    "steps": steps,
                    "result_latex": r"\text{Simplified: } " + sp.latex(result),
                    "plot_expr": result,
                    "markdown_download": md_out,
                }

        # --- MATRIX OPERATIONS ---
        elif category == "Matrix Operations":
            matrix_data = ast.literal_eval(clean_str)
            M = sp.Matrix(matrix_data)
            steps = [r"\text{Primary Matrix } M = " + sp.latex(M)]
            result_latex_list = []
            md_out = f"### Matrix Analysis\n\nPrimary Matrix $M = {sp.latex(M)}$\n\n"

            if extra_matrix_input and extra_matrix_input.strip():
                extra_data = ast.literal_eval(extra_matrix_input.strip())
                N = sp.Matrix(extra_data)
                steps.append(r"\text{Secondary Matrix } N = " + sp.latex(N))
                md_out += f"Secondary Matrix $N = {sp.latex(N)}$\n\n"

                if M.cols == N.rows:
                    prod = M * N
                    steps.append(r"\text{Computing Matrix Multiplication...}")
                    result_latex_list.append(r"M \times N = " + sp.latex(prod))
                    md_out += (
                        f"### Multiplication Output\n\n$M \\times N = {sp.latex(prod)}$\n\n"
                    )
                else:
                    result_latex_list.append(
                        r"\text{Multiplication mismatch: Dimensions } "
                        + f"{M.shape} \\text{{ and }} {N.shape} \\text{{ cannot multiply.}}"
                    )

                if M.shape == N.shape:
                    add_res = M + N
                    steps.append(r"\text{Computing Matrix Addition...}")
                    result_latex_list.append(r"M + N = " + sp.latex(add_res))
                    md_out += f"### Addition Output\n\n$M + N = {sp.latex(add_res)}$\n\n"
            else:
                if M.is_square:
                    det = M.det()
                    steps.append(r"\text{Calculating Determinant...}")
                    result_latex_list.append(r"\det(M) = " + sp.latex(det))
                    md_out += f"Determinant: $\\det(M) = {sp.latex(det)}$\n\n"

                    if det != 0:
                        inv = M.inv()
                        steps.append(r"\text{Calculating Inverse Matrix...}")
                        result_latex_list.append(r"M^{-1} = " + sp.latex(inv))
                        md_out += f"Inverse: $M^{{-1}} = {sp.latex(inv)}$\n\n"
                    else:
                        result_latex_list.append(
# Qubitmath-AI
A mathematical tool to help both secondary and university students 
