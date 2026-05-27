# Uploading Your Project to GitHub

We have already initialized a local Git repository, staged all your project files (while automatically ignoring unnecessary folders like `.venv/`, `models/`, and log files using `.gitignore`), and created your first commit.

To upload this project to the GitHub repository you created, follow these steps:

## Step 1: Open Your Terminal
Open PowerShell, Command Prompt, or Git Bash and navigate to your project directory:
```powershell
cd "c:\Users\admin\Downloads\waf-project (1)\waf-project"
```

## Step 2: Link Your Local Repository to GitHub
Copy the URL of your new GitHub repository (which should look like `https://github.com/YOUR-USERNAME/YOUR-REPO-NAME.git`) and run:
```bash
git remote add origin <YOUR_GITHUB_REPO_URL>
```
*Be sure to replace `<YOUR_GITHUB_REPO_URL>` with your actual repository URL.*

## Step 3: Push Your Code to GitHub
Run the following command to upload your files to the `main` branch on GitHub:
```bash
git push -u origin main
```

---

### Troubleshooting & Credentials
- **Error: `[rejected] main -> main (fetch first)`**
  This happens because your remote GitHub repository was initialized with files (like a `README.md` or `.gitignore`) that you don't have on your local computer. You have two options to fix this:

  * **Option A: Overwrite the remote files (Recommended for new repos)**
    If the files on GitHub (like default README or License) are not important to you, you can force-upload your local project, which will overwrite the remote repo:
    ```bash
    git push -u origin main --force
    ```

  * **Option B: Merge the remote files with your local project**
    If you want to keep files on GitHub and merge them with your local project, pull them first:
    ```bash
    git pull origin main --allow-unrelated-histories
    ```
    *(If there are any merge conflicts, resolve them, commit, and then push again)*
    ```bash
    git push -u origin main
    ```

- **Authentication**: If prompted, you can log in via your browser or paste a GitHub Personal Access Token (PAT).
- **Existing Remote**: If you get an error saying `remote origin already exists`, you can remove it first using:
  ```bash
  git remote remove origin
  ```
  And then retry Step 2.
