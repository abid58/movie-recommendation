import numpy as np
import pandas as pd
def compute_movie_similarity_fast(user_movie_matrix, min_coratings=3):
    
    matrix = user_movie_matrix.values   # use numpy for speed
    n_users, n_movies = matrix.shape
    
    rated_mask = ~np.isnan(matrix)  # rated_mask is a boolean matrix

    
    # Count co-ratings: how many users rated both movies
    co_ratings = rated_mask.T @ rated_mask  # Shape: (n_movies, n_movies)
    
    # Replace NaN with 0 for computation (only for users who rated)
    filled_matrix = np.where(rated_mask, matrix, 0)
    
    # Compute norms for each movie (only counting non-NaN values)
    squared_matrix = np.where(rated_mask, matrix**2, 0)
    norms = np.sqrt(np.sum(squared_matrix, axis=0))  # Shape: (n_movies,)
    norms_matrix = np.outer(norms, norms)   

    # Calculate cosine similarity
    dot_products = filled_matrix.T @ filled_matrix
    with np.errstate(divide='ignore', invalid='ignore'): # Avoid division by zero
        cosine_similarity = dot_products / norms_matrix
        cosine_similarity = np.where(np.isfinite(cosine_similarity), cosine_similarity, np.nan)
    
    similarity = (1 + cosine_similarity) / 2
    
    # Mask out pairs with fewer than min_coratings
    similarity[co_ratings < min_coratings] = np.nan
    
    # Set diagonal to 1
    np.fill_diagonal(similarity, 1.0)
    
    # Convert back to DataFrame
    movie_similarities = pd.DataFrame(
        similarity,
        index=user_movie_matrix.columns,
        columns=user_movie_matrix.columns
    )
    
    return movie_similarities


def compute_movie_similarity(user_movie_matrix, min_coratings=3):
    matrix = user_movie_matrix.values
    n_users, n_movies = matrix.shape
    rated_mask = ~np.isnan(matrix)

    filled_matrix = np.where(rated_mask, matrix, 0)

    # Prepare result matrix, fill with 1 on the diagonal
    similarity = np.full((n_movies, n_movies), np.nan)
    np.fill_diagonal(similarity, 1.0)

    for i in range(n_movies - 1):
        i_ratings = filled_matrix[:, i]
        i_valid = rated_mask[:, i]

        for j in range(i + 1, n_movies):
            j_ratings = filled_matrix[:, j]
            j_valid = rated_mask[:, j]

            # Find overlapping users
            overlap = i_valid & j_valid
            n_common = overlap.sum()
            if n_common < min_coratings:
                continue

            # Get common ratings
            r_i = i_ratings[overlap]
            r_j = j_ratings[overlap]

            # Compute cosine similarity on overlapping subset
            norm_i = np.linalg.norm(r_i)
            norm_j = np.linalg.norm(r_j)
            if norm_i == 0 or norm_j == 0:
                continue

            similarity[i, j] = np.dot(r_i, r_j) / (norm_i * norm_j)
    # fills the lower triangle
    similarity = np.where(np.isnan(similarity), similarity.T, similarity)

    # transform from [-1, 1] to [0, 1]
    similarity = (1 + similarity) / 2
    
    np.fill_diagonal(similarity, 1.0)

    # Convert to DataFrame
    movie_similarities = pd.DataFrame(
        similarity,
        index=user_movie_matrix.columns,
        columns=user_movie_matrix.columns
    )

    return movie_similarities




if __name__ == "__main__":
    test_case_1 = pd.DataFrame({
        'MovieA': [3.0, 3.0, 3.0],
        'MovieB': [3.0, 3.0, 3.0],  # Identical to MovieA
        'MovieC': [2.0, 2.0, 2.0]   # All same value, different from A
    }, index=['User1', 'User2', 'User3'])

    # Expected
    #         MovieA  MovieB  MovieC
    # MovieA    1.00    1.00    1.00
    # MovieB    1.00    1.00    1.00
    # MovieC    1.00    1.00    1.00
    
    # result = compute_movie_similarity_fast(test_case_1, min_coratings=3)
    result = compute_movie_similarity(test_case_1, min_coratings=3)
    print("--------------------------------")
    print("test_case_1:")
    print(result)
 
    
    test_case_2 = pd.DataFrame({
    'MovieA': [5.0, np.nan, np.nan],
    'MovieB': [np.nan, 4.0, np.nan],
    'MovieC': [np.nan, np.nan, 3.0]
    }, index=['User1', 'User2', 'User3'])

    # Expected
    #         MovieA  MovieB  MovieC
    # MovieA    1.00     NaN     NaN
    # MovieB     NaN    1.00     NaN
    # MovieC     NaN     NaN    1.00
    
    # result = compute_movie_similarity_fast(test_case_2, min_coratings=3)
    result = compute_movie_similarity(test_case_2, min_coratings=3)
    print("--------------------------------")
    print("test_case_2:")
    print(result)

    test_case_3 = pd.DataFrame({
    'MovieA': [3.0, 4.0, 5.0, 5.0],  
    'MovieB': [3.0, 4.0, 5.0, np.nan]
    }, index=['User1', 'User2', 'User3', 'User4'])

    # Expected
    #         MovieA  MovieB
    # MovieA    1.00    1.0
    # MovieB    1.00    1.0

# dot = 3*3 + 4*4 +5*5 = 50
# normi = sqrt(3^2+4^2+5^2) = sqrt(50)
# normj = sqrt(3^2+4^2+5^2) = sqrt(50)
# cosine = 50 / (sqrt(50) * sqrt(50)) = 1.0
    
    
    # result = compute_movie_similarity_fast(test_case_3, min_coratings=3)
    result = compute_movie_similarity(test_case_3, min_coratings=3)
    print("--------------------------------")
    print("test_case_3:")
    print(result)
