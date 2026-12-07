"""Fixed expression-only prompt variants. The official baseline stays byte-compatible."""
from .reward import messages


def prompt_messages(expression, config):
    if config["inference"]["prompt"] == "complement100_v1":
        return [{"role": "user", "content": (
            f"Calculate {expression} with standard precedence. Output numeric equations, then FINAL: integer. "
            "For original multiplication with a two-digit first factor, pad a one-digit multiplier with zero. "
            "Four digit products: tens-tens, tens-units, units-tens, units-units. Add middle products, "
            "then the fourth's tens digit. Split this sum into its last digit and entire preceding prefix. "
            "High block: first product plus that prefix. Low block: join this sum's last digit with "
            "the fourth's units digit. For trailing subtraction: compute 100 minus the subtrahend; "
            "add it to low; compute high minus one; add the low-sum prefix before its last two digits; "
            "multiply by 100; add the low-sum last two digits. Otherwise multiply high by 100; "
            "multiply sum's last digit by 10, add the fourth's units digit, then add this to the high part. "
            "Treat empty/all-zero chunks as zero; omit leading zeros. Other calculations: "
            "one operation at a time. One equation per line, no prose.")}]
    if config["inference"]["prompt"] == "arithmetic_tail_v1":
        return [{"role": "user", "content": (
            f"Calculate {expression} using standard order of operations. "
            "Show compact plain-text arithmetic, one equation per line. For an original product "
            "with a two-digit first factor and a one- or two-digit second factor, read a one-digit "
            "multiplier with a leading zero. Split both factors into tens and units. Compute four "
            "single-digit products in order: tens times tens, tens times units, units times tens, "
            "units times units. Add the middle two products. Multiply the first product by 10, "
            "then add that middle sum. Read the fourth product with two decimal digits and add "
            "its tens digit. Multiply this result by 10, then add the fourth product's units digit. "
            "If the original expression has trailing subtraction, subtract that whole original "
            "subtrahend. Otherwise finish with the product. For other calculations, resolve one "
            "operation at a time. End with a separate FINAL: line containing the ordinary integer "
            "answer. Do not include prose.")}]
    if config["inference"]["prompt"] == "four_fact_horner_v1":
        return [{"role": "user", "content": (
            f"Calculate {expression} using standard order of operations. "
            "Show concise plain-text arithmetic, one equation per line. For a product with two "
            "two-digit factors followed by subtraction, split both factors into tens and units "
            "digits. Compute four single-digit products in order: tens times tens, tens times "
            "units, units times tens, units times units. Add the middle two products. Multiply "
            "the first product by 10, then add that middle sum. Multiply this result by 10, "
            "then add the fourth product and subtract the original last number. For other "
            "calculations, resolve one operation at a time. End with a separate FINAL: line "
            "containing the integer answer. Do not include prose.")}]
    if config["inference"]["prompt"] == "subtract_first_v1":
        return [{"role": "user", "content": (
            f"Calculate {expression} using standard order of operations. "
            "Show concise plain-text arithmetic, one equation per line. For a product with two "
            "two-digit factors followed by subtraction, multiply the second factor by the tens digit and the units "
            "digit of the first factor separately. Subtract the original last number from the "
            "units partial product, keeping its minus sign if negative. Scale the tens partial "
            "product by 10, then add the reduced units partial product. For other calculations, "
            "resolve one operation at a time. End with a separate FINAL: line containing the "
            "integer answer. Do not include prose.")}]
    if config["inference"]["prompt"] in {"scaffold_v1", "scaffold_units_first_v1", "scaffold_padded_v1"}:
        result = [{"role": "user", "content": (
            f"Calculate {expression} using standard order of operations. "
            "Show concise plain-text arithmetic, one equation per line. For a product with two "
            "two-digit factors, multiply the second factor by the tens digit and the units digit "
            "of the first factor separately. Scale the tens-digit partial product by 10, add the "
            "ones-digit partial product, then finish the remaining operation. For other calculations, "
            "resolve one operation at a time. End with a separate FINAL: line containing the integer "
            "answer. Do not include prose.")}]
        if config["inference"]["prompt"] == "scaffold_units_first_v1":
            result[0]["content"] += (
                " In every working equation, write each integer's magnitude with its digits in "
                "units-first order, including operands, constants, and results. Keep any sign before "
                "those digits and retain all zeros; do not add spaces between digits. Interpret all "
                "working numerals in that same order. The input expression and FINAL integer use "
                "ordinary digit order.")
        if config["inference"]["prompt"] == "scaffold_padded_v1":
            result[0]["content"] += (
                " In every working equation, write every integer magnitude using exactly four "
                "decimal digits with leading zeros, including operands, constants, and results. "
                "Keep any sign before those digits. The input expression and FINAL integer use "
                "ordinary notation without added leading zeros.")
        return result
    if config["inference"]["prompt"] == "column_v1":
        return [{"role": "user", "content": (
            f"Calculate {expression} using standard order of operations. "
            "For the form a*b-c, a,b,c are the given numbers from left to right. "
            "Let d be the first digit of a and u its last digit. Compute p=b*d, q=b*u, "
            "m=10*p+q, r=m-c. Show d,u,p,q,m,r as integer assignments on separate "
            "plain-text lines. For other expression forms use brief working. "
            "End with a separate FINAL: line containing the integer answer.")}]
    if config["inference"]["prompt"] == "units_first_v1":
        return [{"role": "user", "content": (
            f"Calculate {expression} using standard order of operations. "
            "First write UNITS_FIRST: followed by the answer's digits from the units place "
            "to the highest place, separated by spaces. Put a minus sign before those digits "
            "if the answer is negative. Then write the ordinary signed integer answer on a "
            "separate FINAL: line. Do not include other text.")}]
    if config["inference"]["prompt"] == "official":
        return messages(expression)
    if config["inference"]["prompt"] == "reasoning_v1":
        return [{"role": "user", "content": (
            f"Calculate {expression}. Work through the calculation step by step. "
            "First resolve parentheses, then multiplication, then addition and subtraction. "
            "Show the intermediate values before giving the answer. "
            "End with a separate line FINAL: followed by the integer answer.")}]
    if config["inference"]["prompt"] == "compact_v1":
        return [{"role": "user", "content": (
            f"Calculate {expression} using standard order of operations. "
            "Use at most three short lines: show the intermediate arithmetic, then the final answer. "
            "Use plain text only, with no LaTeX, Markdown, or explanation. "
            "The last line must be FINAL: followed by the integer answer. For example: FINAL: 42")}]
    if config["inference"]["prompt"] == "order_v1":
        return [{"role": "user", "content": (
            f"Calculate {expression}. Resolve parentheses first. Do every multiplication before "
            "any addition or subtraction. Show the intermediate multiplication result, then finish "
            "the calculation. Do not skip the working. Use two or three short plain-text lines, "
            "without LaTeX or explanation. End with a separate line FINAL: followed by the integer answer.")}]
    if config["inference"]["prompt"] == "decompose_v1":
        result = messages(expression)
        result[0]["content"] = result[0]["content"].replace("Show brief working if helpful.",
            "For multiplication, split one factor into tens and ones; show the partial products and add them. "
            "Then finish the calculation.")
        return result
    raise ValueError("Unknown fixed prompt")
