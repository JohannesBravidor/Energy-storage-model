import matplotlib.pyplot as plt
import pandas as pd

def test_plot_dispatch_summary():
    # Sample data for testing
    results = pd.DataFrame({
        'time': pd.date_range(start='2023-01-01', periods=10, freq='H'),
        'cashflow_eur': [100, 150, 200, 250, 300, 350, 400, 450, 500, 550],
        'soc_mwh': [50, 55, 60, 65, 70, 75, 80, 85, 90, 95]
    })
    
    fig_path = 'test_plot.png'
    
    # Call the plotting function
    plot_dispatch_summary(results, fig_path)
    
    # Check if the plot file was created
    assert Path(fig_path).is_file(), "Plot file was not created."

    # Optionally, you can add more assertions to check the content of the plot
    plt.close()  # Close the plot to free memory after testing