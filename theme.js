// Runs before the page paints: apply the saved theme, and refuse to be shown inside another site's frame.
try{var t=localStorage.getItem("kakeibo-theme");if(t==="light"||t==="dark")document.documentElement.dataset.theme=t}catch(e){}
if(window.top!==window.self){document.documentElement.style.display='none'}
