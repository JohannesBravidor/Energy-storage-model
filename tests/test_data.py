from energy_storage_model.data import build_sample_price_series

def test_build_sample_price_series():
    # Test with a fixed seed for reproducibility
    prices = build_sample_price_series(hours=72, seed=7)
    
    # Check the length of the generated price series
    assert len(prices) == 72, "Price series length should be 72 hours."
    
    # Check if prices are within a reasonable range (e.g., 0 to 100)
    assert all(0 <= price <= 100 for price in prices), "Prices should be between 0 and 100."

def test_build_sample_price_series_different_seed():
    # Test with a different seed
    prices1 = build_sample_price_series(hours=72, seed=7)
    prices2 = build_sample_price_series(hours=72, seed=8)
    
    # Check that the price series are different
    assert prices1 != prices2, "Price series should differ with different seeds."