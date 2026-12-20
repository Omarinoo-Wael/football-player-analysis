import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

st.set_page_config(
    page_title="Football Player Analysis",
    page_icon="⚽",
    layout="wide"
)

st.title("⚽ Football Player Analysis")
st.write("Machine Learning - Classification and Clustering")

# Load classification model
classifier = joblib.load('random_forest.joblib')
classifier_features = joblib.load('classifier_features.joblib')

# Load clustering model
kmeans = joblib.load('kmeans_model.joblib')
scaler = joblib.load('scaler.joblib')
reference_data = joblib.load('reference_data.joblib')
scaled_data = joblib.load('scaled_data.joblib')

st.success("All models loaded successfully!")

# Create two sections
tab1, tab2 = st.tabs(["Classification", "Clustering"])

with tab1:
    st.header("Predict Goalscoring Ability")

    st.write("Enter the player's current season statistics")

    col1, col2 = st.columns(2)

    with col1:
        age = st.slider("Age", 15, 45, 25)
        matches = st.slider("Matches Played", 1, 38, 30)
        minutes = st.slider("Minutes Played", 1, 3420, 2000)
        goals = st.slider("Goals", 0, 60, 10)
        assists = st.slider("Assists", 0, 40, 5)

    with col2:
        shots = st.slider("Total Shots", 0, 250, 70)
        sot = st.slider("Shots on Target", 0, 150, 30)
        xg = st.slider("Expected Goals", 0.0, 60.0, 10.0)
        xa = st.slider("Expected Assists", 0.0, 30.0, 5.0)
        key_passes = st.slider("Key Passes per 90", 0.0, 10.0, 1.5)

    goals_p90 = (goals / minutes) * 90
    conversion = goals / shots if shots > 0 else np.nan

    if st.button("Predict Goalscoring Ability"):

        if sot > shots or goals > sot:
            st.error("Please check your goals and shooting statistics.")

        elif minutes > matches * 90:
            st.error("Minutes exceed the selected matches.")

        else:
            player = pd.DataFrame([[
                age, matches, minutes, goals, assists,
                shots, sot, xg, xa, key_passes,
                goals_p90, conversion
            ]], columns=classifier_features)

            prediction = classifier.predict(player)[0]
            probabilities = classifier.predict_proba(player)[0]

            st.success(f"Predicted Next-Season Category: {prediction}")

            st.subheader("Prediction Probabilities")

            probability_df = pd.DataFrame({
                "Category": classifier.classes_,
                "Probability (%)": probabilities * 100
            })

            st.dataframe(probability_df.round(2), hide_index=True)

            st.bar_chart(
                probability_df.set_index("Category")
            )
    st.divider()
    st.subheader("Batch Prediction - CSV Upload")

    uploaded_file = st.file_uploader(
        "Upload player statistics",
        type="csv",
        key="classification_csv"
    )

    if uploaded_file is not None:

        data = pd.read_csv(uploaded_file, low_memory=False)

        st.write("Uploaded Data")
        st.dataframe(data.head())

        required = [
            'age', 'playing_time_mp', 'playing_time_min',
            'fb_gls', 'fb_ast', 'fb_sh', 'fb_sot',
            'us_xg', 'us_xa', 'key_passes_p90'
        ]

        if all(col in data.columns for col in required):

            inputs = data[required].apply(
                pd.to_numeric, errors='coerce'
            )

            inputs['goals_p90'] = (
                inputs['fb_gls'] /
                inputs['playing_time_min'].replace(0, np.nan)
            ) * 90

            inputs['shot_conversion'] = (
                inputs['fb_gls'] /
                inputs['fb_sh'].replace(0, np.nan)
            )

            inputs = inputs.add_suffix('_2425')
            inputs = inputs[classifier_features]

            predictions = classifier.predict(inputs)
            probabilities = classifier.predict_proba(inputs)

            data['Predicted Category'] = predictions

            for i, category in enumerate(classifier.classes_):
                data[f'{category} Probability (%)'] = (
                    probabilities[:, i] * 100
                ).round(2)

            st.success("Predictions completed!")

            st.dataframe(data)

            st.subheader("Prediction Distribution")
            st.bar_chart(data['Predicted Category'].value_counts())

            st.download_button(
                "Download Predictions",
                data.to_csv(index=False),
                "classification_results.csv",
                "text/csv"
            )

        else:
            st.error("Missing required columns.")
            st.write([col for col in required if col not in data.columns])
with tab2:
    st.header("Discover Player Profiles")

    col1, col2 = st.columns(2)

    with col1:
        g90 = st.slider("Goals per 90", 0.0, 2.0, 0.5)
        sh90 = st.slider("Shots per 90", 0.0, 8.0, 3.0)
        xg90 = st.slider("Non-Penalty xG per 90", 0.0, 2.0, 0.4)

    with col2:
        accuracy = st.slider("Shooting Accuracy (%)", 0.0, 100.0, 40.0)
        conversion = st.slider("Goals per Shot", 0.0, 1.0, 0.15)

    cluster_names = {
        0: "Minimal Scoring Involvement",
        1: "Prolific Goalscorer",
        2: "Efficient Finisher",
        3: "Frequent Shooter",
        4: "Occasional Goalscorer"
    }

    if st.button("Find Player Profile"):

        player = pd.DataFrame(
            [[g90, sh90, xg90, accuracy, conversion]],
            columns=scaler.feature_names_in_
        )

        player_scaled = scaler.transform(player)

        cluster = kmeans.predict(player_scaled)[0]

        st.success(f"Cluster {cluster}: {cluster_names[cluster]}")
        st.subheader("5 Most Similar Players")

        # Select players from the same cluster
        mask = reference_data['Cluster'].values == cluster

        cluster_players = reference_data[mask].copy()
        cluster_scaled = scaled_data[mask]

        # Calculate Euclidean distances
        distances = np.linalg.norm(
            cluster_scaled - player_scaled,
            axis=1
        )

        cluster_players['Distance'] = distances

        # Select the five closest players
        nearest = cluster_players.nsmallest(5, 'Distance')

        st.dataframe(
            nearest.round(3),
            hide_index=True
        )
    st.subheader("Cluster Analysis")

    left, right = st.columns(2)

    with left:
        st.write("Cluster Distribution")

        distribution = (
            reference_data['Cluster']
            .map(cluster_names)
            .value_counts()
        )

        st.bar_chart(distribution)

    with right:
        st.write("Your Player Compared to Other Players")

        fig, ax = plt.subplots()

        for i in range(5):
            group = reference_data[
                reference_data['Cluster'] == i
                ]

            ax.scatter(
                group['shots_p90'],
                group['goals_p90'],
                label=cluster_names[i],
                alpha=0.4,
                s=12
            )

        ax.scatter(
            sh90, g90,
            color='black',
            marker='*',
            s=250,
            label='Your Player'
        )

        ax.set_xlabel("Shots per 90")
        ax.set_ylabel("Goals per 90")
        ax.legend(fontsize=7)
        ax.grid(alpha=0.3)

        st.pyplot(fig)
        plt.close(fig)

    st.divider()
    st.subheader("Batch Clustering - CSV Upload")

    cluster_file = st.file_uploader(
        "Upload player statistics for clustering",
        type="csv",
        key="clustering_csv"
    )

    if cluster_file is not None:

        data = pd.read_csv(cluster_file, low_memory=False)

        required = [
            'fb_gls', 'playing_time_min', 'fb_sh',
            'shots_p90', 'np_xg_p90',
            'fb_sot_pct', 'fb_g_sh'
        ]

        if all(col in data.columns for col in required):

            data = data[data['playing_time_min'] >= 270].copy()

            if data.empty:
                st.warning("No players meet the 270-minute minimum.")

            else:
                data['goals_p90'] = (
                    data['fb_gls'] / data['playing_time_min']
                ) * 90

                inputs = data[scaler.feature_names_in_].copy()

                inputs['shots_p90'] = inputs['shots_p90'].fillna(
                    data['fb_sh'] / data['playing_time_min'] * 90
                )

                inputs['fb_g_sh'] = inputs['fb_g_sh'].fillna(0)
                inputs['fb_sot_pct'] = inputs['fb_sot_pct'].fillna(0)

                inputs['np_xg_p90'] = inputs['np_xg_p90'].fillna(
                    reference_data['np_xg_p90'].median()
                )

                if inputs.isnull().any().any():
                    st.error("Some required statistics are missing.")

                else:
                    scaled_inputs = scaler.transform(inputs)

                    data['Cluster'] = kmeans.predict(scaled_inputs)

                    data['Profile'] = data['Cluster'].map(cluster_names)

                    st.success(f"Successfully clustered {len(data)} players!")

                    st.dataframe(data)

                    st.subheader("Cluster Distribution")

                    st.bar_chart(data['Profile'].value_counts())

                    st.download_button(
                        "Download Clustering Results",
                        data.to_csv(index=False),
                        "clustering_results.csv",
                        "text/csv"
                    )

        else:
            st.error("Missing required columns.")
            st.write([col for col in required if col not in data.columns])