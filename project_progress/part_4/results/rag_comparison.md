# Baseline vs improved RAG

## Query: `men slim jeans blue`
Retrieval: mode `and`, 222 products, constraints {}

### Baseline (787 ms)

- Best Product: **JEAFESND4QWQUBZD** Slim Men Blue Jeans  
- Why: This item specifically matches the user’s request for blue, slim‑fit men’s jeans. It offers a classic blue shade, slim cut, and is a single, ready‑to‑wear pair—making it a straightforward, versatile choice for everyday wear.  
- Alternative (optional): **JEAFDZRVABZZ2PQ3** Stretchable Slim Men Blue Jeans (Pack of 2) – a good option if the user wants a slightly stretchable fabric and extra value with two pairs.

### Improved (736 ms, outcome `llm`)

Summary: 8 blue slim jeans for men, priced Rs 489–Rs 1,668, ratings 3.3–5.0.  
Best match: [JEAFESND4QWQUBZD] Slim Men Blue Jeans – Rs 1,319, 5.0/5 rating, 60% off, in stock, true blue color, polycotton fabric.  
Also consider: [JEAFEKQZWYPVGYCJ] Slim Men Blue Jeans – Rs 1,199, 4.3/5 rating, 60% off, in stock.  
Or [JEAF8HYN5B9ZU6FP] Slim Men Blue Jeans – Rs 549, 3.8/5 rating, 64% off, in stock.

## Query: `women printed kurta under 500`
Retrieval: mode `and`, 7 products, constraints {'max_price': 500.0}

### Baseline (605 ms)

- Best Product: KTAFD2U96GQBXCSP Women Printed Cotton Blend Straight Kurta (Blue)  
- Why: This kurta is a printed cotton blend straight style in a classic blue color, making it versatile for casual or semi‑formal wear. It is priced below ₹500, ensuring affordability while still offering good fabric quality and a flattering fit for women.  
- Alternative: KTAFD2U9CPNYSPX7 Women Printed Cotton Blend Straight Kurta (Beige) – another budget‑friendly option in a neutral shade.

### Improved (709 ms, outcome `llm`)

Summary: 4 women’s printed straight kurtas, all Rs 499, ratings 3.4–4.0, all in stock.  
Best match: [KTAFD2U96GQBXCSP] Women Printed Cotton Blend Straight Kurta  (Blue) – 4.0/5 rating, 75% off, perfect casual fit.  
Also consider: [KTAFD2U9CPNYSPX7] Women Printed Cotton Blend Straight Kurta  (Beige) – same price, 4.0/5 rating.  
Or: [KTAFD2U9ZNKJGBGY] Women Printed Cotton Blend Straight Kurta  (Yellow) – same price, 4.0/5 rating.

## Query: `men polo shirt 4 stars`
Retrieval: mode `and`, 432 products, constraints {'min_rating': 4.0}

### Baseline (628 ms)

There are no good products that fit the request based on the retrieved results.

### Improved (487 ms, outcome `llm`)

Summary: 8 polo shirts for men, priced Rs 246–Rs 499, all rated 4.3–5.0/5.  
Best match: [TSHFVUXHTE5KH7RH] Solid Men Polo Neck Dark Blue T-Shirt – 5.0/5 rating, Rs 246, in stock, cotton blend, regular fit.  
Also consider: [TSHFWVYDD2G5USN6] Solid Men Polo Neck Maroon T-Shirt – 4.5/5 rating, Rs 378, in stock.  
[TSHFZQBGBQGXVRHJ] Printed Men Polo Neck Grey T-Shirt – 4.7/5 rating, Rs 449, in stock.

## Query: `red velvet tuxedo`
Retrieval: mode `partial`, 1 products, constraints {}

### Baseline (236 ms)

"There are no good products that fit the request based on the retrieved results."

### Improved (385 ms, outcome `llm`)

Summary: 1 product listed – a velvet baseball cap priced at Rs 599, rating 3.9/5.  
Best match: [CAPFYAMNKRPAERNX] Printed Baseball Cap – velvet fabric, red color, in stock, 40% off.  
Also consider: None – no other items meet the request.  
Note: No product contains the word “tuxedo”; the request cannot be fully satisfied.

## Query: `asdfgh`
Retrieval: mode `empty`, 0 products, constraints {}

### Baseline (414 ms)

"There are no good products that fit the request based on the retrieved results."

### Improved (0 ms, outcome `no_results`)

No product matches "asdfgh". Suggestions: these words do not appear in any product: asdfgh; use fewer or more general words, e.g. the product type and the gender.
