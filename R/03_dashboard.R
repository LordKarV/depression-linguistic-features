library(shiny)
library(tidyverse)
library(tidytext)

# Load dataset
df <- read_csv("data/dataset.csv")

# Keep only Depression vs Normal
clean_df <- df %>%
  filter(
    source == "combined_data",
    combined_status %in% c("Depression", "Normal"),
    !is.na(text)
  ) %>%
  mutate(
    group = combined_status,
    text_clean = str_to_lower(text),
    text_clean = str_replace_all(text_clean, "[^a-z\\s]", " "),
    text_clean = str_squish(text_clean),
    row_id = row_number()
  ) %>%
  filter(text_clean != "")

# Count words
tokens <- clean_df %>%
  select(row_id, group, text_clean) %>%
  unnest_tokens(word, text_clean)

word_counts <- tokens %>%
  count(row_id, name = "word_count")

# Final plotting data
plot_df <- clean_df %>%
  select(row_id, group) %>%
  left_join(word_counts, by = "row_id") %>%
  drop_na()

# Dashboard layout
ui <- fluidPage(
  
  titlePanel("Word Count by Depression Status"),
  
  sidebarLayout(
    
    sidebarPanel(
      sliderInput(
        inputId = "max_words",
        label = "Maximum word count shown:",
        min = 1,
        max = 300,
        value = 100
      )
    ),
    
    mainPanel(
      plotOutput("boxplot"),
      br(),
      tableOutput("summary_table")
    )
  )
)

# Dashboard server
server <- function(input, output) {
  
  filtered_data <- reactive({
    plot_df %>%
      filter(word_count <= input$max_words)
  })
  
  output$boxplot <- renderPlot({
    
    ggplot(
      filtered_data(),
      aes(x = group, y = word_count, fill = group)
    ) +
      geom_boxplot() +
      labs(
        title = paste("Word Count Distribution: Posts <=", input$max_words, "Words"),
        x = "Group",
        y = "Word Count"
      ) +
      theme_minimal()
  })
  
  output$summary_table <- renderTable({
    
    filtered_data() %>%
      group_by(group) %>%
      summarise(
        number_of_posts = n(),
        mean_word_count = round(mean(word_count), 2),
        median_word_count = round(median(word_count), 2),
        sd_word_count = round(sd(word_count), 2)
      )
  })
}

# Run app
shinyApp(ui = ui, server = server)